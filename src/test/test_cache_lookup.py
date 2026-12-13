"""
Cache lookups must be pure reads: no `last_read` / `read_count` bookkeeping, no commit and no ORM
entity loaded into the (shared request) session's identity map. Writing stats on every hit caused
row-level lock contention on hot keys under concurrent load.

The (deprecated) `last_read` / `read_count` columns are intentionally kept in the schema for now,
so that pods / extensions still running an older release keep working during rolling updates
(expand/contract). They are dropped in a later release.
"""

import datetime
import unittest.mock

import pytest
import sqlalchemy
import sqlalchemy.ext.asyncio as sqlasync
import sqlalchemy.orm

import cache_manager
import deliverydb.cache as dc
import deliverydb.cache_async as dca
import deliverydb.model as dm
import odg.extensions_cfg


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _row(
    value: bytes = b'hello',
    delete_after: datetime.datetime | None = None,
) -> unittest.mock.MagicMock:
    row = unittest.mock.MagicMock(spec=['value', 'delete_after'])
    row.value = value
    row.delete_after = delete_after
    return row


def _sync_session(row: unittest.mock.MagicMock | None) -> unittest.mock.MagicMock:
    session = unittest.mock.MagicMock(spec=sqlalchemy.orm.Session)
    session.execute.return_value.one_or_none.return_value = row
    return session


def _async_session(row: unittest.mock.MagicMock | None) -> unittest.mock.AsyncMock:
    session = unittest.mock.AsyncMock(spec=sqlasync.AsyncSession)
    result = unittest.mock.MagicMock(spec=sqlalchemy.Result)
    result.one_or_none.return_value = row
    session.execute.return_value = result
    return session


def _assert_pure_select(session: unittest.mock.Mock):
    session.get.assert_not_called()
    session.commit.assert_not_called()
    session.add.assert_not_called()

    statement = session.execute.call_args.args[0]
    assert isinstance(statement, sqlalchemy.Select)
    # only the needed columns are selected, not the full ORM entity
    assert {column.name for column in statement.selected_columns} == {'value', 'delete_after'}


def _cache_id(name: str) -> str:
    return name.ljust(32, '0')


def _cache_entry(
    name: str,
    value: bytes = b'hello',
    delete_after: datetime.datetime | None = None,
    last_update: datetime.datetime | None = None,
) -> dm.DBCache:
    return dm.DBCache(
        id=_cache_id(name),
        descriptor={},
        delete_after=delete_after,
        costs=0,
        size=len(value),
        value=value,
        # only set explicitly if given, otherwise rely on the server default
        **({'last_update': last_update} if last_update else {}),
    )


def _read_stats(
    db_session: sqlalchemy.orm.Session,
    id: str,
) -> tuple[datetime.datetime | None, int | None]:
    return db_session.execute(
        sqlalchemy.text('SELECT last_read, read_count FROM cache WHERE id = :id'),
        {'id': id},
    ).one()


# --- unit tests (mocked session) ---


def test_find_cached_value_hit_is_pure_read():
    session = _sync_session(_row(value=b'hello'))

    assert dc.find_cached_value(db_session=session, id='foo') == b'hello'
    _assert_pure_select(session)


def test_find_cached_value_miss():
    session = _sync_session(None)

    assert dc.find_cached_value(db_session=session, id='foo') is None
    session.commit.assert_not_called()


def test_find_cached_value_stale():
    session = _sync_session(_row(delete_after=_now() - datetime.timedelta(minutes=1)))

    assert dc.find_cached_value(db_session=session, id='foo') is None
    session.commit.assert_not_called()


def test_find_cached_value_not_yet_stale():
    fresh = _now() + datetime.timedelta(minutes=1)
    session = _sync_session(_row(value=b'hello', delete_after=fresh))

    assert dc.find_cached_value(db_session=session, id='foo') == b'hello'


@pytest.mark.asyncio
async def test_find_cached_value_async_hit_is_pure_read():
    session = _async_session(_row(value=b'hello'))

    assert await dca.find_cached_value(db_session=session, id='foo') == b'hello'
    _assert_pure_select(session)


@pytest.mark.asyncio
async def test_find_cached_value_async_miss():
    session = _async_session(None)

    assert await dca.find_cached_value(db_session=session, id='foo') is None
    session.commit.assert_not_called()


@pytest.mark.asyncio
async def test_find_cached_value_async_stale():
    session = _async_session(_row(delete_after=_now() - datetime.timedelta(minutes=1)))

    assert await dca.find_cached_value(db_session=session, id='foo') is None
    session.commit.assert_not_called()


@pytest.mark.asyncio
async def test_find_cached_value_async_not_yet_stale():
    fresh = _now() + datetime.timedelta(minutes=1)
    session = _async_session(_row(value=b'hello', delete_after=fresh))

    assert await dca.find_cached_value(db_session=session, id='foo') == b'hello'


# --- against the migrated database ---


def test_find_cached_value_against_db(db_session: sqlalchemy.orm.Session):
    hit = _cache_entry('hit', value=b'hello')
    stale = _cache_entry('stale', delete_after=_now() - datetime.timedelta(minutes=1))
    db_session.add_all([hit, stale])
    db_session.commit()
    db_session.expunge_all()

    assert dc.find_cached_value(db_session=db_session, id=_cache_id('hit')) == b'hello'
    assert dc.find_cached_value(db_session=db_session, id=_cache_id('stale')) is None
    assert dc.find_cached_value(db_session=db_session, id=_cache_id('miss')) is None

    # no ORM entity was loaded into the identity map and nothing is pending to be flushed
    assert len(db_session.identity_map) == 0
    assert not db_session.dirty

    # the deprecated read stats are not touched anymore (`read_count` keeps its insert default)
    assert _read_stats(db_session=db_session, id=_cache_id('hit')) == (None, 0)


@pytest.mark.asyncio
async def test_find_cached_value_async_against_db(db_session_async: sqlasync.AsyncSession):
    hit = _cache_entry('hit', value=b'hello')
    stale = _cache_entry('stale', delete_after=_now() - datetime.timedelta(minutes=1))
    db_session_async.add_all([hit, stale])
    await db_session_async.commit()
    db_session_async.expunge_all()

    for name, expected_value in (('hit', b'hello'), ('stale', None), ('miss', None)):
        value = await dca.find_cached_value(db_session=db_session_async, id=_cache_id(name))
        assert value == expected_value, name

    assert len(db_session_async.identity_map) == 0
    assert not db_session_async.dirty

    last_read, read_count = (
        await db_session_async.execute(
            sqlalchemy.text('SELECT last_read, read_count FROM cache WHERE id = :id'),
            {'id': _cache_id('hit')},
        )
    ).one()
    assert (last_read, read_count) == (None, 0)


def test_schema_keeps_legacy_read_stat_columns_for_old_releases(db_session: sqlalchemy.orm.Session):
    """
    Older releases (old delivery-service replicas during a rolling update, not yet upgraded
    extensions) still select, insert and order by `last_read` / `read_count`. Those statements
    must keep working against the schema of this release.
    """
    columns = {
        column['name']: column
        for column in sqlalchemy.inspect(db_session.get_bind()).get_columns('cache')
    }
    assert columns['last_read']['nullable']
    assert columns['read_count']['nullable']

    # legacy write (old `DBCache` model inserts `read_count` explicitly)
    db_session.execute(
        sqlalchemy.text(
            'INSERT INTO cache (id, descriptor, costs, size, value, read_count, revision) '
            "VALUES (:id, '{}', 0, 5, :value, 0, 0)",
        ),
        {'id': _cache_id('legacy'), 'value': b'hello'},
    )
    # write by this release
    db_session.add(_cache_entry('current'))
    db_session.commit()

    # legacy read + legacy pruning order (default weights of older releases)
    rows = db_session.execute(
        sqlalchemy.text(
            'SELECT id, last_read, read_count, value FROM cache ORDER BY '
            'coalesce(extract(epoch FROM (now() - last_read)) / 60, 0) * -1 + read_count * 10',
        ),
    ).all()

    assert len(rows) == 2
    # entries written by this release still sort as before (`read_count` must not be NULL,
    # otherwise the whole legacy pruning expression evaluates to NULL)
    assert all(row.read_count == 0 for row in rows)


@pytest.mark.asyncio
async def test_prune_cache_prunes_least_recently_updated_first(
    db_session_async: sqlasync.AsyncSession,
):
    now = _now()
    ages = {
        'oldest': datetime.timedelta(days=3),
        'older': datetime.timedelta(days=2),
        'recent': datetime.timedelta(minutes=1),
    }
    db_session_async.add_all(
        [_cache_entry(name, value=b'hello', last_update=now - age) for name, age in ages.items()],
    )
    await db_session_async.commit()
    db_session_async.expunge_all()
    entry_size = len(b'hello')

    cfg = odg.extensions_cfg.CacheManagerConfig(
        delivery_service_url='foo',
        min_pruning_bytes=entry_size,
    )
    await cache_manager.prune_cache(
        cache_size_bytes=3 * entry_size,
        cfg=cfg,
        db_session=db_session_async,
    )

    remaining = (await db_session_async.execute(sqlalchemy.select(dm.DBCache.id))).scalars().all()
    # default weights prune by age: the two least recently updated entries are deleted
    assert remaining == [_cache_id('recent')]

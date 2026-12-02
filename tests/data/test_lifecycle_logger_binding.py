"""
Regression tests: DataGateway and SqlPartitionedLoader expose ``logger`` as a
plain attribute bound to the wrapped resource's logger, not as a property.

LifecycleCore's GC finalizer cannot evaluate a property at leak time, so with
a property the "garbage collected without being closed" warning went to the
``boti.core.lifecycle`` module logger and never reached the resource's logger.
"""

from __future__ import annotations

import gc

from boti_data.db import SqlDatabaseResource, SqlPartitionedLoader
from boti_data.gateway import DataGateway

from ._partitioned_sql_loader_shared import User, _create_user_db


def _capture_warnings(resource: SqlDatabaseResource) -> list[str]:
    seen: list[str] = []
    resource.logger.warning = lambda msg, *a, **kw: seen.append(msg)  # type: ignore[method-assign]
    return seen


def test_leaked_loader_warns_on_the_resource_logger(tmp_path) -> None:
    config = _create_user_db(tmp_path, [{"id": 1, "status": "active", "description": "a"}])
    resource = SqlDatabaseResource(config)
    try:
        seen = _capture_warnings(resource)
        loader = SqlPartitionedLoader(config, resource=resource)
        assert loader.logger is resource.logger
        del loader
        gc.collect()
        assert any("garbage collected" in msg for msg in seen), seen
    finally:
        resource.close()


def test_leaked_gateway_warns_on_the_resource_logger(tmp_path) -> None:
    config = _create_user_db(tmp_path, [{"id": 1, "status": "active", "description": "a"}])
    gateway = DataGateway(config, table=User.__tablename__)
    resource = gateway.resource
    try:
        seen = _capture_warnings(resource)
        assert gateway.logger is resource.logger
        del gateway
        gc.collect()
        assert any("garbage collected" in msg for msg in seen), seen
    finally:
        resource.close()

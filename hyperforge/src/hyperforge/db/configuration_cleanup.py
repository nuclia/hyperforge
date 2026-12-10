import asyncio
import datetime
from importlib.metadata import version

from nucliadb_telemetry import errors
from nucliadb_telemetry.errors import setup_error_handling
from nucliadb_telemetry.logs import setup_logging
from nucliadb_telemetry.settings import LogLevel, LogSettings

from hyperforge.db import logger
from hyperforge.db.agents import CONFIGURATION_PURGE_RETENTION, AgentManager
from hyperforge.db.settings import DataManagerSettings


async def cleanup_deleted_configurations(
    manager: AgentManager,
    older_than: datetime.timedelta = CONFIGURATION_PURGE_RETENTION,
):
    logger.info("Cleaning up deleted configurations")
    configurations = await manager.get_expired_deleted_configurations(
        older_than=older_than
    )
    logger.info(
        "Found deleted configurations to clean up", extra={"count": len(configurations)}
    )

    for configuration in configurations:
        try:
            logger.info(
                "Purging deleted configuration",
                extra={
                    "account": configuration["account"],
                    "agent_id": configuration["agent_id"],
                    "config_id": configuration["config_id"],
                },
            )
            await manager.purge_deleted_configuration(
                account=configuration["account"],
                agent_id=configuration["agent_id"],
                config_id=configuration["config_id"],
            )
        except Exception as exc:
            errors.capture_exception(exc)
            logger.error(
                "Failed to purge deleted configuration",
                exc_info=exc,
                extra={
                    "account": configuration["account"],
                    "agent_id": configuration["agent_id"],
                    "config_id": configuration["config_id"],
                },
            )


async def cronjob(manager: AgentManager):
    await cleanup_deleted_configurations(manager)


def run():  # pragma: no cover
    asyncio.run(_main())


async def _main():
    log_settings = LogSettings(logger_levels={"hyperforge.server": LogLevel.INFO})
    setup_logging(settings=log_settings)
    setup_error_handling(version("hyperforge"))
    data_manager_settings = DataManagerSettings()
    manager = await AgentManager.from_settings(settings=data_manager_settings)
    await manager.initialize()
    try:
        await cronjob(manager)
    finally:
        await manager.finalize()

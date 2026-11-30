import logging
import os
import sys

FMT = "[%(levelname)-7s] %(name)s: %(message)s"

# Logger that SMRF sets up when it is run on its own
SMRF_LOGGER = "smrf"


def setup_logging(config: dict, logger_names: tuple[str, ...] = (SMRF_LOGGER,)) -> None:
    """
    Send the given loggers to log_file when it is set, otherwise to the console.

    Parameters
    ----------
    config : dict
        The system section of the user config
    logger_names : tuple of str, optional
        Names of the loggers to set up, which share one handler
    """
    log_file = config.get("log_file", None)
    if log_file is None:
        handler = logging.StreamHandler(sys.stdout)
    else:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handler = logging.FileHandler(log_file, mode="a")

    handler.setFormatter(logging.Formatter(FMT))
    for name in logger_names:
        named_logger = logging.getLogger(name)

        # Replace handlers from an earlier setup so output goes to this
        # config's destination
        for previous in named_logger.handlers[:]:
            named_logger.removeHandler(previous)
            previous.close()

        named_logger.addHandler(handler)
        named_logger.setLevel(config.get("log_level", "info").upper())


def get_logger(
    name: str, config: dict, external_logger: logging.Logger | None = None
) -> logging.Logger:
    """
    Get the logger to use, set up from the config unless one is passed in.

    Parameters
    ----------
    name : str
        Name of the logger to return when no external logger is given
    config : dict
        The system section of the user config
    external_logger : logging.Logger, optional
        Logger from a calling program, such as AWSM

    Returns
    -------
    logging.Logger
        The external logger when given, otherwise the logger for name
    """
    if external_logger is not None:
        return external_logger

    setup_logging(config)
    return logging.getLogger(name)

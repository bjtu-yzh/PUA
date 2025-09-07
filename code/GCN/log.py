import logging
import sys


def config_logging(file_name):
    file_handler = logging.FileHandler(file_name, mode='a', encoding="utf8")
    formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(module)s.%(lineno)d %(message)s', datefmt="%Y/%m/%d %H:%M:%S")
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter('[%(asctime)s %(levelname)s] %(message)s', datefmt="%Y/%m/%d %H:%M:%S"))

    logging.basicConfig(
        level=logging.NOTSET,
        handlers=[file_handler, console_handler],
    )

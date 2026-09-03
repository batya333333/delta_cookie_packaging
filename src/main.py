import cv2
import logging

from system.logger import configure_logger
from system.main_controller import MainController


def main():
    logger = configure_logger(level=logging.DEBUG)
    logger.info("Starting Delta Cookie Packaging Pipeline")

    controller = None
    try:
        controller = MainController()
        controller.run()
    except KeyboardInterrupt:
        logger.info("Execution interrupted by user")
    except Exception as exc:
        logger.exception("Unhandled error: %s", exc)
    finally:
        if controller:
            controller.shutdown()
        cv2.destroyAllWindows()
        logger.info("Resources cleaned up")


if __name__ == "__main__":
    main()
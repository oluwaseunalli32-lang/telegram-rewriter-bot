import os
import io
import asyncio
import logging
from collections import defaultdict

from dotenv import load_dotenv

# Load environment before importing ai_processor.
load_dotenv()

from telethon import TelegramClient
from telethon.sessions import StringSession
from telethon.errors import AuthKeyDuplicatedError
from telethon.tl.types import (
    MessageMediaPhoto,
    DocumentAttributeFilename,
)

from aiogram import Bot
from aiogram.client.default import DefaultBotProperties
from aiogram.types import (
    BufferedInputFile,
    InputMediaPhoto,
)

import database
from ai_processor import (
    rewrite_text,
    remove_watermarks_from_bytes,
    remove_watermarks_from_video_bytes,
    remove_watermarks_from_gif_bytes,
    get_watermark_profile,
)

# ============================================================
# ENVIRONMENT
# ============================================================

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
API_ID_RAW = os.getenv("API_ID", "").strip()
API_HASH = os.getenv("API_HASH", "").strip()
TELEGRAM_SESSION = os.getenv("TELEGRAM_SESSION", "").strip()

SOURCE_CHANNELS_RAW = os.getenv("SOURCE_CHANNELS", "").strip()

if SOURCE_CHANNELS_RAW:
    SOURCE_CHANNELS = []
    for value in SOURCE_CHANNELS_RAW.replace(";", ",").replace("\n", ",").split(","):
        value = value.strip()
        if not value:
            continue
        try:
            channel_id = int(value)
        except ValueError:
            raise RuntimeError(
                f"Invalid channel ID in SOURCE_CHANNELS: {value!r}"
            )
        if channel_id not in SOURCE_CHANNELS:
            SOURCE_CHANNELS.append(channel_id)
else:
    # Backward compatibility with the old single-channel variable.
    # If neither SOURCE_CHANNELS nor SOURCE_CHANNEL is configured,
    # monitor the four currently configured source channels by default.
    legacy_source = os.getenv("SOURCE_CHANNEL", "").strip()
    if legacy_source:
        SOURCE_CHANNELS = [int(legacy_source)]
    else:
        SOURCE_CHANNELS = [
            -1003593544389,
            -1001221034321,
            -1004380133751,
            -1004466131466,
        ]

TARGET_CHANNEL = int(
    os.getenv("TARGET_CHANNEL", "-1004415621706")
)

POLL_INTERVAL = max(
    1,
    int(os.getenv("POLL_INTERVAL", "3")),
)
FAILED_MESSAGE_RETRY_INTERVAL = max(
    10,
    int(os.getenv("FAILED_MESSAGE_RETRY_INTERVAL", "60")),
)

try:
    API_ID = int(API_ID_RAW)
except ValueError:
    API_ID = 0

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

# A single Telethon client is shared by all source pollers.  Protect reconnects
# so simultaneous polling failures do not repeatedly tear down a healthy socket.
telegram_connection_lock = asyncio.Lock()
telegram_connection_generation = 0


class TelegramSessionInvalidError(RuntimeError):
    """Raised when Telegram has revoked/invalidated the StringSession."""


async def ensure_telegram_connected():
    """Reconnect the shared Telethon client after a temporary network drop."""
    global telegram_connection_generation

    if user_client is None:
        raise RuntimeError("Telegram user client is not configured.")

    async with telegram_connection_lock:
        if user_client.is_connected():
            return

        logger.warning("🔌 Telegram connection is down; reconnecting...")
        await user_client.connect()

        if not user_client.is_connected():
            raise ConnectionError("Telethon did not reconnect successfully.")

        if not await user_client.is_user_authorized():
            raise TelegramSessionInvalidError(
                "Telegram StringSession is no longer authorized. Generate a new session."
            )

        telegram_connection_generation += 1
        logger.info("✅ Telegram user client reconnected.")


async def telegram_request(operation, description="Telegram request", attempts=3):
    """Run a Telethon operation with bounded transport-error recovery."""
    global telegram_connection_generation

    for attempt in range(1, attempts + 1):
        request_generation = telegram_connection_generation

        try:
            await ensure_telegram_connected()
            request_generation = telegram_connection_generation
            return await operation()
        except AuthKeyDuplicatedError as exc:
            logger.critical(
                "Telegram invalidated this session because it was used from "
                "multiple IPs/instances. Stop every other bot instance and "
                "generate a fresh TELEGRAM_SESSION."
            )
            raise TelegramSessionInvalidError(
                "Telegram StringSession was invalidated (AuthKeyDuplicatedError). "
                "A fresh StringSession is required."
            ) from exc
        except (ConnectionError, OSError, asyncio.TimeoutError) as exc:
            logger.warning(
                "⚠️ %s lost its connection (attempt %d/%d): %s",
                description, attempt, attempts, exc,
            )

            # Only the first poller observing this connection generation resets
            # it. Other pollers wait and reuse the newly established connection.
            async with telegram_connection_lock:
                if telegram_connection_generation == request_generation:
                    try:
                        if user_client.is_connected():
                            await user_client.disconnect()
                    except Exception:
                        logger.debug("Error while closing stale Telegram connection", exc_info=True)

                    await user_client.connect()
                    if not user_client.is_connected():
                        raise ConnectionError("Telethon reconnect attempt failed.")
                    if not await user_client.is_user_authorized():
                        raise TelegramSessionInvalidError(
                            "Telegram StringSession is no longer authorized. Generate a new session."
                        )
                    telegram_connection_generation += 1
                    logger.info("✅ Telegram connection restored.")

            if attempt >= attempts:
                raise
            await asyncio.sleep(min(2 ** attempt, 8))


# ============================================================
# TELEGRAM CLIENT
# ============================================================

if not TELEGRAM_SESSION:
    user_client = None
else:
    logger.info("🔐 Using Telegram StringSession.")
    user_client = TelegramClient(
        StringSession(TELEGRAM_SESSION),
        API_ID,
        API_HASH,
    )

bot = Bot(
    token=BOT_TOKEN,
    default=DefaultBotProperties(parse_mode=None),
)

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".gif",
    ".mp4",
    ".mov",
    ".m4v",
    ".webm",
}

# ============================================================
# VALIDATION
# ============================================================

def validate_environment():
    if not BOT_TOKEN:
        raise RuntimeError("BOT_TOKEN is missing.")
    if not API_ID:
        raise RuntimeError("API_ID is missing or invalid.")
    if not API_HASH:
        raise RuntimeError("API_HASH is missing.")
    if not TELEGRAM_SESSION:
        raise RuntimeError("TELEGRAM_SESSION is missing.")
    if not SOURCE_CHANNELS:
        raise RuntimeError("SOURCE_CHANNELS is empty.")
    if not TARGET_CHANNEL:
        raise RuntimeError("TARGET_CHANNEL is missing.")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise RuntimeError("OPENAI_API_KEY is missing.")


# ============================================================
# MEDIA HELPERS
# ============================================================

def get_filename(message):
    if not message or not message.media:
        return "image.jpg"

    document = getattr(message, "document", None)
    if document:
        for attr in getattr(document, "attributes", []) or []:
            if isinstance(attr, DocumentAttributeFilename):
                return attr.file_name

    return "image.jpg"


def get_media_type(message):
    if isinstance(message.media, MessageMediaPhoto):
        return "photo"

    document = getattr(message, "document", None)
    if document:
        mime = (
            getattr(document, "mime_type", "") or ""
        ).lower()

        if mime == "image/gif":
            return "animation"
        if mime.startswith("video/"):
            return "video"
        if mime.startswith("image/"):
            return "image"

        filename = get_filename(message).lower()

        for ext in SUPPORTED_EXTENSIONS:
            if filename.endswith(ext):
                if ext == ".gif":
                    return "animation"
                if ext in {
                    ".mp4",
                    ".mov",
                    ".m4v",
                    ".webm",
                }:
                    return "video"
                if ext in {
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".webp",
                }:
                    return "image"

    return "document"


async def download_media(message):
    buf = io.BytesIO()
    await telegram_request(
        lambda: user_client.download_media(message, file=buf),
        description=f"download media for message {getattr(message, 'id', '?')}",
    )
    return buf.getvalue()


# ============================================================
# CAPTION
# ============================================================

async def prepare_caption(message):
    caption = message.message or ""
    return await rewrite_text(caption) if caption else None


# ============================================================
# CLEAN + POST
# ============================================================

async def post_clean_outputs(clean_bytes, caption, filename):
    """Post exactly one cleaned image for each source image."""
    if not clean_bytes:
        return False

    await bot.send_photo(
        TARGET_CHANNEL,
        photo=BufferedInputFile(
            clean_bytes,
            filename="clean.png",
        ),
        caption=caption,
    )

    logger.info(
        "📤 Posted exactly one cleaned image | file=%s",
        filename,
    )
    return True


async def send_single(message, source_channel):
    try:
        media_type = (
            get_media_type(message)
            if message.media
            else "text"
        )

        logger.info(
            "📨 New source message %s | source=%s | cleanup=%s | type=%s | file=%s",
            message.id,
            source_channel,
            get_watermark_profile(source_channel),
            media_type,
            get_filename(message),
        )

        # --------------------------------------------------------
        # TEXT ONLY
        # --------------------------------------------------------
        if not message.media:
            caption = await prepare_caption(message)
            if caption:
                await bot.send_message(
                    TARGET_CHANNEL,
                    caption,
                )
            return True

        filename = get_filename(message)
        original = await download_media(message)

        if not original:
            logger.error(
                "❌ Download failed for %s from %s",
                message.id,
                source_channel,
            )
            return False

        caption = await prepare_caption(message)

        # --------------------------------------------------------
        # STILL IMAGE
        # --------------------------------------------------------
        if media_type in {"photo", "image"}:
            cleaned = await remove_watermarks_from_bytes(
                original,
                filename,
                source_channel,
            )

            if cleaned:
                logger.info(
                    "🧼 Clean still generated for %s from %s",
                    message.id,
                    source_channel,
                )
                return await post_clean_outputs(
                    cleaned,
                    caption,
                    filename,
                )

            logger.error(
                "🛑 Cleanup failed for still %s from %s. Original image will NOT be reposted; message remains pending for retry.",
                message.id,
                source_channel,
            )
            return False

        # --------------------------------------------------------
        # GIF / VIDEO -> ONE CLEAN STILL
        # --------------------------------------------------------
        if media_type == "animation":
            cleaned = await remove_watermarks_from_gif_bytes(
                original,
                filename,
                source_channel,
            )
        elif media_type == "video":
            cleaned = await remove_watermarks_from_video_bytes(
                original,
                filename,
                source_channel,
            )
        else:
            cleaned = None

        if media_type in {"animation", "video"}:
            if cleaned:
                logger.info(
                    "🧼 Motion converted to one clean still for %s from %s",
                    message.id,
                    source_channel,
                )
                return await post_clean_outputs(
                    cleaned,
                    caption,
                    filename,
                )

            logger.warning(
                "⚠️ Motion %s from %s could not be converted to a clean still; "
                "original motion is NOT reposted.",
                message.id,
                source_channel,
            )
            return False

        # --------------------------------------------------------
        # OTHER DOCUMENT
        # --------------------------------------------------------
        await bot.send_document(
            TARGET_CHANNEL,
            document=BufferedInputFile(
                original,
                filename=filename,
            ),
            caption=caption,
        )
        return True

    except TelegramSessionInvalidError:
        raise
    except Exception:
        logger.exception(
            "❌ Failed processing message %s from source %s",
            message.id,
            source_channel,
        )
        return False


# ============================================================
# ALBUM PROCESSING
# ============================================================

async def process_album(messages, source_channel):
    messages = sorted(
        messages,
        key=lambda m: m.id,
    )

    logger.info(
        "📦 Processing album from %s | %d items | cleanup=%s",
        source_channel,
        len(messages),
        get_watermark_profile(source_channel),
    )

    caption = None

    for msg in messages:
        if msg.message:
            caption = await rewrite_text(msg.message)
            break

    photo_outputs = []

    for msg in messages:
        if not msg.media:
            continue

        filename = get_filename(msg)
        media_type = get_media_type(msg)
        original = await download_media(msg)

        if not original:
            logger.error(
                "❌ Album item %s from %s could not be downloaded.",
                msg.id,
                source_channel,
            )
            return False

        if media_type in {"photo", "image"}:
            cleaned = await remove_watermarks_from_bytes(
                original,
                filename,
                source_channel,
            )
            if not cleaned:
                logger.error(
                    "🛑 Cleanup failed for album item %s from %s. Original item will NOT be reposted.",
                    msg.id,
                    source_channel,
                )
                return False
            photo_outputs.append((cleaned, filename))

        elif media_type == "animation":
            cleaned = await remove_watermarks_from_gif_bytes(
                original,
                filename,
                source_channel,
            )
            if not cleaned:
                return False

            await post_clean_outputs(
                cleaned,
                caption,
                filename,
            )
            caption = None

        elif media_type == "video":
            cleaned = await remove_watermarks_from_video_bytes(
                original,
                filename,
                source_channel,
            )
            if not cleaned:
                return False

            await post_clean_outputs(
                cleaned,
                caption,
                filename,
            )
            caption = None

        else:
            await bot.send_document(
                TARGET_CHANNEL,
                document=BufferedInputFile(
                    original,
                    filename=filename,
                ),
                caption=caption,
            )
            caption = None

    # Telegram media groups max out at 10 photos.
    if photo_outputs:
        for start in range(0, len(photo_outputs), 10):
            chunk = photo_outputs[start:start + 10]
            group = []

            for idx, (image_bytes, filename) in enumerate(chunk):
                group.append(
                    InputMediaPhoto(
                        media=BufferedInputFile(
                            image_bytes,
                            filename="clean.png",
                        ),
                        caption=(
                            caption
                            if idx == 0
                            else None
                        ),
                    )
                )

            await bot.send_media_group(
                TARGET_CHANNEL,
                media=group,
            )

            caption = None

    return True


# ============================================================
# DATABASE STATE -- ONE POSITION PER SOURCE
# ============================================================

def get_last_processed(source_channel):
    try:
        return database.get_last_processed(
            source_channel,
        )
    except Exception:
        logger.exception(
            "⚠️ Could not read last processed message for source %s",
            source_channel,
        )
        return None


def set_last_processed(source_channel, message_id):
    try:
        return database.set_last_processed(
            source_channel,
            message_id,
        )
    except Exception:
        logger.exception(
            "⚠️ Could not save last processed ID %s for source %s",
            message_id,
            source_channel,
        )
        return False


# ============================================================
# ONE SOURCE POLLER
# ============================================================

async def process_channel(source_channel):
    last_id = get_last_processed(source_channel)

    if last_id is None:
        while last_id is None:
            try:
                latest = await telegram_request(
                    lambda: user_client.get_messages(source_channel, limit=1),
                    description=f"read initial position for source {source_channel}",
                    attempts=5,
                )
            except TelegramSessionInvalidError:
                raise
            except Exception:
                logger.exception(
                    "⚠️ Could not read initial position for source %s; will retry.",
                    source_channel,
                )
                await asyncio.sleep(max(POLL_INTERVAL, 5))
                continue

            if latest:
                last_id = latest[0].id
                set_last_processed(
                    source_channel,
                    last_id,
                )

                logger.info(
                    "📌 Source %s initial position set to message %s. "
                    "Existing posts will not be replayed.",
                    source_channel,
                    last_id,
                )
            else:
                # An empty channel is still safe to poll from message ID zero.
                last_id = 0

    logger.info(
        "📡 Polling source %s starting after %s | cleanup=%s",
        source_channel,
        last_id or 0,
        get_watermark_profile(source_channel),
    )

    while True:
        try:
            retry_delay = POLL_INTERVAL
            messages = await telegram_request(
                lambda: user_client.get_messages(
                    source_channel,
                    min_id=last_id or 0,
                    limit=100,
                    reverse=True,
                ),
                description=f"poll source {source_channel}",
            )

            if messages:
                logger.info(
                    "📨 Found %d new source message(s) in %s",
                    len(messages),
                    source_channel,
                )

                groups = defaultdict(list)
                normal = []

                for msg in messages:
                    if msg.grouped_id:
                        groups[msg.grouped_id].append(msg)
                    else:
                        normal.append(msg)

                work = [
                    (
                        min(m.id for m in group),
                        "album",
                        group,
                    )
                    for group in groups.values()
                ]

                work += [
                    (
                        msg.id,
                        "single",
                        msg,
                    )
                    for msg in normal
                ]

                work.sort(key=lambda item: item[0])

                for _, kind, payload in work:
                    if kind == "single":
                        msg = payload

                        logger.info(
                            "➡️ Processing message %s from source %s (%s)",
                            msg.id,
                            source_channel,
                            get_media_type(msg) if msg.media else "text",
                        )

                        ok = await send_single(
                            msg,
                            source_channel,
                        )

                        if ok:
                            last_id = max(
                                last_id or 0,
                                msg.id,
                            )
                            set_last_processed(
                                source_channel,
                                last_id,
                            )
                        else:
                            logger.warning(
                                "⏸️ Message %s from %s remains pending. Retrying after %s seconds.",
                                msg.id,
                                source_channel,
                                FAILED_MESSAGE_RETRY_INTERVAL,
                            )
                            retry_delay = FAILED_MESSAGE_RETRY_INTERVAL
                            break

                    else:
                        group = payload
                        first = min(
                            m.id for m in group
                        )

                        logger.info(
                            "➡️ Processing album starting at %s from source %s (%d items)",
                            first,
                            source_channel,
                            len(group),
                        )

                        ok = await process_album(
                            group,
                            source_channel,
                        )

                        if ok:
                            last_id = max(
                                last_id or 0,
                                max(m.id for m in group),
                            )
                            set_last_processed(
                                source_channel,
                                last_id,
                            )
                        else:
                            logger.warning(
                                "⏸️ Album starting at %s from %s remains pending. Retrying after %s seconds.",
                                first,
                                source_channel,
                                FAILED_MESSAGE_RETRY_INTERVAL,
                            )
                            retry_delay = FAILED_MESSAGE_RETRY_INTERVAL
                            break

            await asyncio.sleep(retry_delay)

        except (asyncio.CancelledError, TelegramSessionInvalidError):
            raise

        except Exception:
            logger.exception(
                "❌ Polling error for source %s",
                source_channel,
            )
            await asyncio.sleep(POLL_INTERVAL)


# ============================================================
# STARTUP
# ============================================================

async def main():
    validate_environment()

    logger.info(
        "🚀 Starting Telegram Image Recreation Bot..."
    )

    logger.info(
        "📌 Sources (%d): %s",
        len(SOURCE_CHANNELS),
        SOURCE_CHANNELS,
    )

    logger.info(
        "📌 Target: %s",
        TARGET_CHANNEL,
    )

    logger.info(
        "🔐 Telegram authentication: StringSession"
    )

    logger.info(
        "🧹 Watermark removal: ENABLED (channel-independent: Cappersfree.com + Cappersfree + Pickssman)"
    )

    logger.info(
        "🖼️ Still images: full-image, location-independent search"
    )

    logger.info(
        "🎞️ GIF/MP4: representative frame -> ONE clean still"
    )

    logger.info(
        "🚫 GIF/MP4 will NOT be reposted as animation"
    )

    logger.info(
        "📝 Caption: remove '*' + remove source/target mentions"
    )

    logger.info(
        "♾️ OpenAI application image-count limit: NONE"
    )

    logger.info(
        "🧩 Image variations: OFF | exactly one cleaned image per source image"
    )

    logger.info(
        "🎨 OpenAI quality: %s",
        os.getenv("OPENAI_IMAGE_QUALITY", "low"),
    )

    logger.info(
        "🤖 OpenAI model: %s",
        os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2"),
    )

    await user_client.connect()

    if not await user_client.is_user_authorized():
        await user_client.disconnect()
        raise RuntimeError(
            "Telegram StringSession is not authorized."
        )

    me = await user_client.get_me()

    logger.info(
        "✅ Telegram account authenticated: %s | @%s",
        me.first_name or "",
        me.username or "",
    )

    logger.info(
        "✅ Telegram user client connected!"
    )

    # Resolve every source before starting the pollers.
    # If a configured source no longer exists or is inaccessible, skip it
    # instead of crashing the entire bot.
    active_source_channels = []

    for source_channel in SOURCE_CHANNELS:
        try:
            entity = await telegram_request(
                lambda: user_client.get_entity(source_channel),
                description=f"resolve source {source_channel}",
            )
        except TelegramSessionInvalidError:
            raise
        except Exception as exc:
            logger.error(
                "⚠️ Source %s could not be resolved and will be skipped: %s",
                source_channel,
                exc,
            )
            continue

        active_source_channels.append(source_channel)

        logger.info(
            "✅ Source resolved: %s | id=%s | cleanup=%s",
            getattr(entity, "title", None) or source_channel,
            source_channel,
            get_watermark_profile(source_channel),
        )

    if not active_source_channels:
        raise RuntimeError(
            "None of the configured SOURCE_CHANNELS could be resolved. "
            "Check the channel IDs and Telegram account access."
        )

    logger.info(
        "📌 Active sources (%d): %s",
        len(active_source_channels),
        active_source_channels,
    )

    target_entity = await telegram_request(
        lambda: user_client.get_entity(TARGET_CHANNEL),
        description=f"resolve target {TARGET_CHANNEL}",
    )

    logger.info(
        "✅ Target resolved: %s | id=%s",
        getattr(target_entity, "title", None) or TARGET_CHANNEL,
        TARGET_CHANNEL,
    )

    # One independent poller per active source channel.
    tasks = [
        asyncio.create_task(
            process_channel(source_channel),
            name=f"source-{source_channel}",
        )
        for source_channel in active_source_channels
    ]

    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()

        await asyncio.gather(
            *tasks,
            return_exceptions=True,
        )

        try:
            await user_client.disconnect()
        except Exception:
            pass

        try:
            await bot.session.close()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("🛑 Bot stopped.")
    except Exception:
        logger.exception("💥 Fatal startup error.")
        raise

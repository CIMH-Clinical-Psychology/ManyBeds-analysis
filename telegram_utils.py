#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 09:14:09 2026

@author: simon.kern

One-way Telegram helpers: send messages / forward errors to a user or group.

Uses the plain Telegram Bot HTTP API via `requests`. This is the simplest and
most robust option for send-only notifications; the async `python-telegram-bot`
framework would force an event loop we do not need here.
"""
import html
import functools
import traceback
from pathlib import Path

import requests

import env

BOT_TOKEN = env.TELEGRAM_BOT_TOKEN
CHAT_ID = env.TELEGRAM_CHAT_ID  # user id or group/channel id

API_URL = "https://api.telegram.org/bot{token}/sendMessage"
MAX_LEN = 4096  # Telegram hard limit per message


def _chunks(text, size):
    """Split text into pieces of at most `size` characters."""
    return [text[i:i + size] for i in range(0, len(text), size)] or [""]


def send_message(text, chat_id=None, token=None, as_code=True):
    """Send a text message to a Telegram chat.

    Escapes the text and (optionally) wraps it in a code block so that
    arbitrary content, including special characters, is delivered verbatim.
    Long messages are split across several messages to respect Telegram's
    per-message length limit.

    Parameters
    ----------
    text : str
        Message body. Converted to str if necessary.
    chat_id : str or int, optional
        Target chat. Defaults to the module-level CHAT_ID.
    token : str, optional
        Bot token. Defaults to the module-level BOT_TOKEN.
    as_code : bool
        Wrap the message in a <pre> code block for monospace, safe rendering.

    Returns
    -------
    list
        The parsed JSON response of each sent message.
    """
    token = token or BOT_TOKEN
    chat_id = chat_id or CHAT_ID
    if not token or not chat_id:
        raise ValueError("BOT_TOKEN and CHAT_ID must be set.")

    text = str(text)
    # Reserve room for the <pre></pre> wrapper so escaped chunks never overflow.
    wrap = "<pre>{}</pre>"
    budget = MAX_LEN - (len(wrap.format("")) if as_code else 0)

    url = API_URL.format(token=token)
    responses = []
    for chunk in _chunks(text, budget):
        escaped = html.escape(chunk)
        body = wrap.format(escaped) if as_code else escaped
        resp = requests.post(url, data={
            "chat_id": chat_id,
            "text": body,
            "parse_mode": "HTML",
        })
        resp.raise_for_status()
        responses.append(resp.json())
    return responses


def send_document(path, caption=None, chat_id=None, token=None):
    """Send a file (e.g. an HTML report) to a Telegram chat.

    The file is uploaded as a document, so it arrives as a downloadable
    attachment. Note: Telegram does not render HTML inline in the chat;
    on mobile, tapping the file opens it in the device's browser/viewer,
    which is not always reliable for self-contained HTML. For a guaranteed
    in-app view, host the HTML and `send_message` the URL instead.

    Parameters
    ----------
    path : str or Path
        File to upload.
    caption : str, optional
        Short text shown with the file (plain text, max 1024 chars).
    chat_id : str or int, optional
        Target chat. Defaults to the module-level CHAT_ID.
    token : str, optional
        Bot token. Defaults to the module-level BOT_TOKEN.

    Returns
    -------
    dict
        The parsed JSON response.
    """
    token = token or BOT_TOKEN
    chat_id = chat_id or CHAT_ID
    if not token or not chat_id:
        raise ValueError("BOT_TOKEN and CHAT_ID must be set.")

    path = Path(path)
    url = "https://api.telegram.org/bot{}/sendDocument".format(token)
    with open(path, "rb") as f:
        resp = requests.post(
            url,
            data={"chat_id": chat_id, "caption": (caption or "")[:1024]},
            files={"document": (path.name, f)},
        )
    resp.raise_for_status()
    return resp.json()


def notify_errors(func=None, *, chat_id=None, token=None, reraise=True):
    """Decorator that forwards any raised exception to Telegram.

    The full traceback is sent as a code block, then the exception is
    re-raised (unless `reraise=False`). Usable bare or with arguments:

        @notify_errors
        def job(): ...

        @notify_errors(chat_id=123, reraise=False)
        def job(): ...
    """
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception:
                tb = traceback.format_exc()
                try:
                    send_message(
                        "Error in {}:\n\n{}".format(fn.__name__, tb),
                        chat_id=chat_id, token=token,
                    )
                except Exception:
                    # Never let the notifier mask the original error.
                    pass
                if reraise:
                    raise
        return wrapper

    # Called as @notify_errors (bare) vs @notify_errors(...) (with args).
    return decorator(func) if callable(func) else decorator


def get_chat_id(token=None):
    """Discover chat ids from the bot's recent updates.

    Send a message to your bot (or add it to the group and post there) first,
    then call this to read the chat id. Prints one line per chat that has
    recently messaged the bot and returns them as {chat_id: chat_info}.

    Note: Telegram only keeps updates for ~24h and getUpdates does not work
    while a webhook is set.
    """
    token = token or BOT_TOKEN
    if not token:
        raise ValueError("BOT_TOKEN must be set.")

    url = "https://api.telegram.org/bot{}/getUpdates".format(token)
    resp = requests.get(url)
    resp.raise_for_status()

    chats = {}
    for upd in resp.json().get("result", []):
        msg = upd.get("message") or upd.get("channel_post") or {}
        chat = msg.get("chat")
        if chat:
            chats[chat["id"]] = chat

    if not chats:
        print("No chats found. Message the bot first, then retry.")
    for cid, chat in chats.items():
        name = (chat.get("title") or chat.get("username")
                or chat.get("first_name", ""))
        print("{}\t{}\t{}".format(cid, chat.get("type"), name))
    return chats

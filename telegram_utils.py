#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 09:14:09 2026

@author: simon.kern

Telegram helpers for the ManyBeds automatization, in two halves.

Passive (send-only): send_message / send_document / notify_errors /
enable_forward_exceptions, used by automatization.py and data_checks.py to
report what the checks found.

Active (read commands): running this module as a script polls the chat for
new messages and runs the commands it finds there:

    python telegram_utils.py              # read the chat and run commands
    python telegram_utils.py --register   # offer the commands in our chat only

Both halves are tied to the one chat in env.TELEGRAM_CHAT_ID: commands from
any other chat are ignored, and the command menu is registered for that chat
alone, so the bot offers nothing to anybody else who finds it.

Meant to be called once a minute from cron:

    * * * * * cd /path/to/ManyBeds-analysis && python telegram_utils.py

Add a command by decorating a function with @command(name, help) - see
force_rescan / send_errors at the bottom. Nothing else needs changing, the
dispatcher and /help pick it up on their own.

Uses the plain Telegram Bot HTTP API via `requests`. This is the simplest and
most robust option for what we do here; the async `python-telegram-bot`
framework would force an event loop we do not need.
"""
import html
import json
import socket
import subprocess
import sys
import tempfile
import time
import functools
import threading
import traceback
from pathlib import Path

import requests
from filelock import FileLock, Timeout

import env

BOT_TOKEN = env.TELEGRAM_BOT_TOKEN
CHAT_ID = env.TELEGRAM_CHAT_ID  # user id or group/channel id

API_URL = "https://api.telegram.org/bot{token}/sendMessage"
MAX_LEN = 4096  # Telegram hard limit per message

# where the id of the last handled update is remembered between the one-minute
# cron runs. NOT in /tmp (wiped on reboot, the bot would then re-run commands
# from up to 24h ago) and NOT in the Nextcloud folder (it changes on every
# chat message, which would be sync noise every minute)
STATE_FILE = Path.home() / '.manybeds-telegram-bot.json'
# only one poll at a time: a command can run far longer than the minute until
# the next cron tick, and force_rescan must not be started twice
POLL_LOCK = Path(tempfile.gettempdir()) / 'manybeds-telegram-poll.lock'
COMMAND_TIMEOUT = 3600  # seconds a single command may take before it is killed
# cron starts us once a minute, but nobody wants to wait a minute for a
# command to be picked up. So one run polls several times, spread over the
# minute, instead of only looking once right at the top of it
POLL_REPEATS = 5   # how often one cron run reads the chat
POLL_EVERY = 10    # seconds between those reads

# Telegram throttles bots: roughly one message per second to a chat, and only
# ~20 per minute to a *group*. The automatization sends one message per
# recording, so a run over many recordings walks straight into that and gets
# HTTP 429 "Too Many Requests". MIN_INTERVAL keeps a gap between our own
# sends so it mostly does not happen, MAX_RETRIES catches the rest.
MIN_INTERVAL = 3.0    # seconds between two sends. 3 = the group limit
MAX_RETRIES = 2       # further attempts after a 429, so 3 tries in total
MAX_RETRY_WAIT = 60   # never sleep longer than this for one retry

_last_send = 0.0      # time.monotonic() of the last POST, for MIN_INTERVAL


def _post(url, data, files=None):
    """POST to the Telegram API, staying inside the rate limit.

    Waits until MIN_INTERVAL has passed since the previous call, and on a 429
    sleeps for as long as Telegram asks for and tries again, up to MAX_RETRIES
    times. Telegram puts the number of seconds it wants us to wait into
    `parameters.retry_after`, so we use that rather than guessing. Every other
    error status raises as it did before.

    Returns
    -------
    dict
        The parsed JSON response.
    """
    global _last_send

    for attempt in range(MAX_RETRIES + 1):
        wait = MIN_INTERVAL - (time.monotonic() - _last_send)
        if wait > 0:
            time.sleep(wait)

        if files:
            # a retry sends the same handles again, so rewind them first,
            # else the second attempt uploads an empty file
            for value in files.values():
                handle = value[1] if isinstance(value, tuple) else value
                if hasattr(handle, 'seek'):
                    handle.seek(0)

        resp = requests.post(url, data=data, files=files, timeout=30)
        _last_send = time.monotonic()

        if resp.status_code != 429:
            resp.raise_for_status()
            return resp.json()

        if attempt == MAX_RETRIES:
            break
        try:
            retry_after = float(resp.json()['parameters']['retry_after'])
        except Exception:
            retry_after = MIN_INTERVAL
        time.sleep(min(retry_after, MAX_RETRY_WAIT))

    resp.raise_for_status()  # out of retries, let the 429 through


def _chunks(text, size, escape=True):
    """Split text into HTML-safe pieces of at most `size` characters.

    The escaping happens here and not on the finished chunk, for two reasons:
    escaping grows the text ('&' -> '&amp;') and would push a chunk over the
    limit, and a chunk boundary must never fall inside an entity, which would
    send Telegram broken HTML. Splits on line breaks wherever it can, so a
    message with several log lines stays readable.
    """
    esc = html.escape if escape else (lambda s: s)
    chunks, current = [], ''

    for raw_line in str(text).split('\n'):
        line = esc(raw_line)
        if len(line) > size:
            # one line that does not fit at all. Flush, then cut it up. Cut
            # the raw line, not the escaped one, so no entity is torn apart:
            # 6 chars is the longest escape of a single character (&#x27;)
            if current:
                chunks += [current]
                current = ''
            step = max(1, size // 6)
            chunks += [esc(raw_line[i:i + step])
                       for i in range(0, len(raw_line), step)]
            continue

        candidate = f'{current}\n{line}' if current else line
        if len(candidate) > size:
            chunks += [current]
            current = line
        else:
            current = candidate

    if current or not chunks:
        chunks += [current]
    return chunks


def send_message(text, chat_id=None, token=None, as_code=True, escape=True,
                 notify=True, title=None):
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
    escape : bool
        Escape the text, so that it arrives exactly as it is. Set to False to
        send own HTML markup (<b>, <i>, <a>, ...), and then escape whatever
        comes from a file or a user yourself.
    notify : bool
        Make a sound on the phone. Set to False for a message that is only
        there to be read later, e.g. a run in which nothing happened.
    title : str, optional
        A short heading, sent in bold *outside* the code block and repeated on
        every chunk. Use it for what the message is about (e.g. the recording
        id), so that stays readable while the body stays monospace.

    Returns
    -------
    list
        The parsed JSON response of each sent message.
    """
    token = token or BOT_TOKEN
    chat_id = chat_id or CHAT_ID
    if not token or not chat_id:
        raise ValueError("BOT_TOKEN and CHAT_ID must be set.")

    wrap = "<pre>{}</pre>" if as_code else "{}"
    header = f'<b>{html.escape(str(title))}</b>\n' if title is not None else ''
    # Reserve room for the header and the wrapper, so no chunk ever overflows
    budget = MAX_LEN - len(header) - len(wrap.format(""))

    url = API_URL.format(token=token)
    responses = []
    for chunk in _chunks(text, budget, escape=escape):
        responses.append(_post(url, {
            "chat_id": chat_id,
            "text": header + wrap.format(chunk),
            "parse_mode": "HTML",
            "disable_notification": not notify,
        }))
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
        return _post(url,
                     {"chat_id": chat_id, "caption": (caption or "")[:1024]},
                     files={"document": (path.name, f)})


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


# state of enable_forward_exceptions(), so that disable can put it all back
_forwarding = None


def _send_traceback(exc_type, exc_value, exc_tb, chat_id=None, token=None,
                    context=None):
    """send one traceback to telegram, never raising if that fails"""
    tb = ''.join(traceback.format_exception(exc_type, exc_value, exc_tb))
    where = f'{socket.gethostname()}'
    if context:
        where += f' - {context}'
    try:
        send_message(f'Uncaught exception on {where}:\n\n{tb}',
                     chat_id=chat_id, token=token)
    except Exception:
        # the notifier must never mask or replace the original exception
        traceback.print_exc()


def enable_forward_exceptions(chat_id=None, token=None, context=None,
                              threads=True, ipython=False):
    """forward every uncaught exception of this process to telegram.

    Call this once at the top of a script, and any exception that is not
    caught anywhere gets its full traceback sent to telegram before it is
    shown as usual. The exception itself is not swallowed or changed: the
    normal traceback still goes to stderr and the process still dies.

    Three hooks are installed, because one is not enough to catch everything:

    - ``sys.excepthook`` for the main thread of a plain ``python script.py``
    - ``threading.excepthook`` for exceptions that kill a worker thread,
      which never reach sys.excepthook
    - IPython's custom exception handler, because IPython/Spyder catch
      exceptions themselves and never call sys.excepthook at all. Without
      this, running the automatization cell by cell in Spyder would report
      nothing.

    KeyboardInterrupt, SystemExit and meg_utils.misc.Stop (which subclasses
    KeyboardInterrupt) are not forwarded: those mean somebody stopped the
    script on purpose.

    Calling this twice is harmless, the second call replaces the first.

    Parameters
    ----------
    chat_id, token : str or int, optional
        Where to send. Defaults to the module-level CHAT_ID / BOT_TOKEN.
    context : str, optional
        Free text put into the message next to the host name, e.g. the name
        of the job, so several jobs on one machine can be told apart.
    threads : bool
        Also hook threading.excepthook.
    ipython : bool
        Also hook IPython, if this runs inside one.

    See Also
    --------
    disable_forward_exceptions : take the hooks back out
    notify_errors : the same thing for a single function, as a decorator
    """
    global _forwarding
    if _forwarding is not None:
        disable_forward_exceptions()

    # a deliberate stop is not an error. Stop subclasses KeyboardInterrupt
    ignore = (KeyboardInterrupt, SystemExit)

    state = {'excepthook': sys.excepthook,
             'threading_excepthook': None,
             'ipython_shell': None}

    def hook(exc_type, exc_value, exc_tb):
        if not issubclass(exc_type, ignore):
            _send_traceback(exc_type, exc_value, exc_tb, chat_id=chat_id,
                            token=token, context=context)
        return state['excepthook'](exc_type, exc_value, exc_tb)

    sys.excepthook = hook

    if threads:
        state['threading_excepthook'] = threading.excepthook

        def thread_hook(args):
            if not issubclass(args.exc_type, ignore):
                thread = getattr(args.thread, 'name', '?')
                _send_traceback(args.exc_type, args.exc_value, args.exc_traceback,
                                chat_id=chat_id, token=token,
                                context=f'{context or ""} thread {thread}'.strip())
            return state['threading_excepthook'](args)

        threading.excepthook = thread_hook

    if ipython:
        try:
            from IPython import get_ipython
            shell = get_ipython()
        except Exception:
            shell = None
        if shell is not None:
            def ipython_hook(shell, etype, value, tb, tb_offset=None):
                if not issubclass(etype, ignore):
                    _send_traceback(etype, value, tb, chat_id=chat_id,
                                    token=token, context=context)
                # show it the way IPython normally would
                return shell.showtraceback((etype, value, tb),
                                           tb_offset=tb_offset)
            # BaseException, so that a bare `raise` in a cell is covered too
            shell.set_custom_exc((BaseException,), ipython_hook)
            state['ipython_shell'] = shell

    _forwarding = state


def disable_forward_exceptions():
    """undo enable_forward_exceptions(), putting the original hooks back

    Safe to call when forwarding was never enabled, then it does nothing.
    """
    global _forwarding
    if _forwarding is None:
        return

    sys.excepthook = _forwarding['excepthook']
    if _forwarding['threading_excepthook'] is not None:
        threading.excepthook = _forwarding['threading_excepthook']
    if _forwarding['ipython_shell'] is not None:
        _forwarding['ipython_shell'].set_custom_exc((), None)
    _forwarding = None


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


# ---------------------------------------------------------------------------
# the active half: read commands out of the chat and run them
# ---------------------------------------------------------------------------

COMMANDS = {}  # name -> (function, help text), filled by @command


def command(name, help=''):
    """register a function as a chat command.

    The function is called with the argument string that followed the command
    in the chat ('' if there was none) and returns the text to reply with, or
    None to stay silent. Anything it raises is caught by the dispatcher and
    reported to the chat, so one broken command cannot stop the others.

    Adding a command is only this decorator - /help and the dispatcher read
    COMMANDS, and --register hands the same list to Telegram.

    Parameters
    ----------
    name : str
        Command name without the slash, e.g. 'force_rescan'.
    help : str
        One line shown by /help and in Telegram's command menu.
    """
    def decorator(fn):
        COMMANDS[name] = (fn, help)
        return fn
    return decorator


def get_updates(offset=None, token=None, timeout=0):
    """fetch new updates for the bot.

    Parameters
    ----------
    offset : int, optional
        First update id we still want. Passing it also tells Telegram that
        everything below it was handled and may be dropped.
    timeout : int
        Seconds to long-poll. 0 (the default) returns at once, which is what
        a cron job wants.

    Returns
    -------
    list
        The raw update dicts.
    """
    token = token or BOT_TOKEN
    if not token:
        raise ValueError("BOT_TOKEN must be set.")
    url = "https://api.telegram.org/bot{}/getUpdates".format(token)
    params = {"timeout": timeout}
    if offset is not None:
        params["offset"] = offset
    resp = requests.get(url, params=params, timeout=timeout + 30)
    resp.raise_for_status()
    return resp.json().get("result", [])


def _read_offset(state_file):
    try:
        return json.loads(Path(state_file).read_text()).get('offset')
    except Exception:
        return None  # no state yet, or unreadable - start from what is there


def _write_offset(state_file, offset):
    Path(state_file).write_text(json.dumps({
        'offset': offset,
        'updated': time.strftime('%Y-%m-%d %H:%M:%S')}))


def _parse_command(text):
    """'/force_rescan@MyBot some args' -> ('force_rescan', 'some args')

    Returns (None, '') for a message that is not a command. The leading slash
    is optional, and the '@BotName' suffix that Telegram adds in groups is
    stripped.
    """
    text = (text or '').strip()
    if not text:
        return None, ''
    head, _, args = text.partition(' ')
    head = head.lstrip('/').split('@')[0].lower()
    return (head, args.strip()) if head in COMMANDS else (None, '')


def poll_commands(token=None, chat_id=None, state_file=STATE_FILE):
    """read new chat messages and run the commands in them.

    Call once a minute from cron. Only messages from `chat_id` are acted on:
    the bot token is enough for anyone who has it to message the bot, and
    force_rescan deletes a file and starts a scan, so it must not be open to
    whoever finds it.

    The offset is written *before* the commands run, on purpose. A command
    that crashes the process would otherwise be read again on the next tick
    and run forever. At-most-once is the right trade here - a command that
    silently did not run is a nuisance, one that reruns every minute is not.

    Returns
    -------
    list
        (command, reply) of everything that was handled this run.
    """
    token = token or BOT_TOKEN
    chat_id = str(chat_id or CHAT_ID)

    # a command can run much longer than the minute until the next cron tick
    lock = FileLock(POLL_LOCK, timeout=0)
    try:
        lock.acquire()
    except Timeout:
        return []  # still busy. Quietly - this fires every minute

    try:
        updates = get_updates(offset=_read_offset(state_file), token=token)
        if not updates:
            return []
        _write_offset(state_file, max(u['update_id'] for u in updates) + 1)

        handled = []
        for update in updates:
            msg = update.get('message') or update.get('channel_post') or {}
            if str(msg.get('chat', {}).get('id')) != chat_id:
                continue  # not our chat, ignore it completely
            name, args = _parse_command(msg.get('text'))
            if name is None:
                continue  # ordinary chatter, not for us

            fn, _ = COMMANDS[name]
            try:
                reply = fn(args)
            except Exception:
                reply = f'failed:\n{traceback.format_exc()}'
            if reply:
                send_message(reply, chat_id=chat_id, token=token,
                             title=f'/{name}')
            handled += [(name, reply)]
        return handled
    finally:
        lock.release()


def register_commands(token=None, chat_id=None):
    """offer the command menu in our own chat, and nowhere else

    Without a scope, Telegram registers the list for *every* chat the bot is
    in and for everyone who opens a private chat with it, which advertises
    force_rescan to anybody who finds the bot. BotCommandScopeChat ties the
    menu to one chat id instead.

    The menu is only what Telegram offers for autocompletion - it is not what
    decides who may run a command. poll_commands() ignores every message that
    does not come from `chat_id`, with or without this.

    Also clears the default scope, to take back a list that was registered
    globally before.

    Only needs running when the commands change, not on every poll.
    """
    token = token or BOT_TOKEN
    chat_id = chat_id or CHAT_ID
    if not token or not chat_id:
        raise ValueError("BOT_TOKEN and CHAT_ID must be set.")
    url = "https://api.telegram.org/bot{}/{}".format(token, '{}')

    # take back an earlier global registration, so the commands stop showing
    # up for everybody. Empty scope = the default one
    resp = requests.post(url.format('deleteMyCommands'), json={}, timeout=30)
    resp.raise_for_status()

    scope = {'type': 'chat', 'chat_id': chat_id}
    commands = [{'command': name, 'description': (help or name)[:256]}
                for name, (_, help) in sorted(COMMANDS.items())]
    resp = requests.post(url.format('setMyCommands'),
                         json={'commands': commands, 'scope': scope}, timeout=30)
    resp.raise_for_status()
    print(f'cleared the global command list, and registered {len(commands)} '
          f'command(s) for chat {chat_id} only: '
          f'{", ".join(c["command"] for c in commands)}')
    return resp.json()


# --- the commands themselves ------------------------------------------------
# config is imported inside the handlers, not at the top: this module is
# otherwise standalone (env + requests), and the poll runs every minute

@command('help', 'list the commands this bot knows')
def _help(args=''):
    return '\n'.join(f'/{name:14} {help}'
                     for name, (_, help) in sorted(COMMANDS.items()))


@command('force_rescan', 'forget all known problems and run automatization.py once')
def _force_rescan(args=''):
    """delete automatization-problems.json, then run a full scan.

    Deleting the record is what makes this a *force*: send_logs only reports
    a message that is not in the record yet, so without this a rescan would
    find the same problems and say nothing about them.
    """
    import config
    problems_file = config.nextcloud_dir / 'automatization-problems.json'
    n_known = len(json.loads(problems_file.read_text())) if problems_file.exists() else 0
    problems_file.unlink(missing_ok=True)

    # config.py sits next to automatization.py in the repo. NOT Path(__file__):
    # Spyder can run this file with __file__ missing from the globals, and then
    # the command fails with a NameError instead of doing anything
    script = Path(config.__file__).with_name('automatization.py')
    lines = [f'ran {script.name}']
    try:
        # no stdin: the script must never sit and wait for a person
        proc = subprocess.run([sys.executable, str(script)],
                              cwd=script.parent, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True,
                              timeout=COMMAND_TIMEOUT)
    except subprocess.TimeoutExpired:
        return '\n'.join(lines + [f'ABORTED: still running after '
                                  f'{COMMAND_TIMEOUT / 60:.0f} min, killed it'])

    if proc.returncode:
        lines += [f'{script.name} finished with failure code {proc.returncode}']
    else:
        lines += [f'{script.name} finished succesfully!']

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or '').strip().splitlines()[-15:]
        lines += ['last output:'] + tail
    return '\n'.join(lines)


@command('send_errors', 'summarize everything in automatization-problems.json')
def _send_errors(args=''):
    """report what is currently wrong with the data.

    Reads the record rather than the recordings, so it is instant and says
    the same thing that the checks last said - including problems that were
    already reported once and are therefore never sent again by themselves.
    """
    import config
    problems_file = config.nextcloud_dir / 'automatization-problems.json'
    if not problems_file.exists():
        return f'{problems_file.name} does not exist, nothing checked yet'
    record = json.loads(problems_file.read_text())

    lines, n_err, n_warn, n_files = [], 0, 0, 0
    for file_id, levels in sorted(record.items()):
        # an entry used to be a dict with its own timestamp, take the message
        # out of those, the same way send_logs does
        text = lambda e: e['msg'] if isinstance(e, dict) else e
        errors = [text(e) for e in levels.get('error', [])]
        warnings = [text(e) for e in levels.get('warning', [])]
        if not errors and not warnings:
            continue
        n_err += len(errors)
        n_warn += len(warnings)
        n_files += 1
        lines += [f'{file_id}  ({len(errors)} error(s), {len(warnings)} warning(s))'
                  f'  last checked {levels.get("last_update", "?")}']
        lines += [f'    ERROR   {m}' for m in errors]
        lines += [f'    WARNING {m}' for m in warnings]
        lines += ['']

    if not n_files:
        return f'{len(record)} recording(s) checked, none of them has a problem'
    head = (f'{n_files} of {len(record)} recording(s) have problems: '
            f'{n_err} error(s), {n_warn} warning(s)')
    return '\n'.join([head, ''] + lines)


if __name__ == '__main__':
    if len(sys.argv) == 1:            # the cron case: read chat, run commands
        for i in range(POLL_REPEATS):
            if i:
                time.sleep(POLL_EVERY)
            for name, _ in poll_commands():
                print(f'handled /{name}')
    elif sys.argv[1] == '--register':
        register_commands()
    else:
        print(f'usage: telegram_utils.py [--register]\n\n'
              f'without arguments, reads new chat messages and runs the '
              f'commands in them:\n' + _help())

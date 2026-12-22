"""
ChatBot - Permissions on retrieved documents (RAG ACL)

Off by default: with RAG_ACL unset every function here is a pass-through and
the RAG path behaves exactly as before.

With RAG_ACL=true a chunk is returned to a caller only when its
`allowed_groups` property (text[], exact match, case-sensitive) contains

    one of the caller's groups,  or  user:<caller's name>,  or  public

The caller comes from app.core.identity (trusted reverse-proxy header). The
restriction is a Weaviate filter handed to the vector query itself, so hidden
chunks are never ranked, counted or fetched. There is no admin bypass.

Documents without an ACL (ingested before this feature, or with no groups):
    RAG_ACL_DEFAULT=private (default)  hidden from everyone
    RAG_ACL_DEFAULT=public             a collection that has no allowed_groups
                                       property at all is searched unfiltered;
                                       new documents ingested without groups
                                       are stored as "public"
Once a collection has the property, chunks in it without a value are hidden
under either setting (Weaviate cannot pre-filter on "property missing" unless
the collection was created with indexNullState) - re-ingest them with groups.

Environment:
    RAG_ACL          true to enable (default false). Set it for the chatbot
                     and for the document manager (docman).
    RAG_ACL_DEFAULT  private (default) or public. Anything else is private.
"""
# Imports
import logging
import os
import re
import time

from weaviate.classes.config import DataType, Property, Tokenization
from weaviate.classes.query import Filter

# Local imports
from app.core import identity

logger = logging.getLogger(__name__)

# Settings
RAG_ACL = os.environ.get("RAG_ACL", "false").strip().lower() == "true"
RAG_ACL_DEFAULT = "public" if os.environ.get("RAG_ACL_DEFAULT", "").strip().lower() == "public" else "private"

PROPERTY = "allowed_groups"
PUBLIC = "public"
USER_PREFIX = "user:"
MAX_GROUPS = 32                 # per document
MAX_INPUT = 4096                # characters of raw group list accepted
CACHE_SECONDS = 60              # how long a "collection has the property" answer is reused
# A group or user name: ASCII letters, digits and . _ @ + - (no colon, so a
# group can never be mistaken for a user:<name> entry), at most 64 characters.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@+-]{0,63}")

_callers = {}                   # socket session id -> Identity
_has_property = {}              # collection -> time until which it is known to have PROPERTY


def enabled() -> bool:
    """True when RAG_ACL is on."""
    return RAG_ACL


# Who is asking - one Identity per socket session, taken at connect time
def connect(session_id, environ):
    """Remember the caller behind a socket session. No-op when off."""
    if RAG_ACL:
        _callers[session_id] = identity.from_environ(environ)


def disconnect(session_id):
    """Forget a socket session."""
    _callers.pop(session_id, None)


def caller(session_id):
    """Identity for a socket session, or None (treated as an anonymous caller)."""
    return _callers.get(session_id)


# Names
def parse_groups(value) -> list:
    """
    Validate the groups given for a document being ingested: a comma separated
    string or a list of `group`, `user:<name>` or `public`. Returns a clean,
    de-duplicated list; raises ValueError on anything else.
    """
    if value is None:
        return []
    if isinstance(value, str):
        if len(value) > MAX_INPUT:
            raise ValueError("allowed_groups: too long")
        value = value.split(",")
    elif not isinstance(value, (list, tuple)):
        raise ValueError("allowed_groups: names must be text")
    groups = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError("allowed_groups: names must be text")
        item = item.strip()
        if not item:
            continue
        name = item[len(USER_PREFIX):] if item.startswith(USER_PREFIX) else item
        if not NAME.fullmatch(name):
            raise ValueError("allowed_groups: names may use letters, digits and . _ @ + - (max 64)")
        if item not in groups:
            groups.append(item)
        if len(groups) > MAX_GROUPS:
            raise ValueError(f"allowed_groups: at most {MAX_GROUPS} entries")
    return groups


def caller_tokens(who) -> list:
    """
    The allowed_groups values that let this caller see a chunk. Always holds
    `public`; an authenticated caller adds user:<name> and their groups. Names
    outside the NAME character set are dropped, never rewritten.
    """
    tokens = [PUBLIC]
    if who is not None and who.authenticated:
        if isinstance(who.user, str) and NAME.fullmatch(who.user):
            tokens.append(USER_PREFIX + who.user)
        tokens.extend(g for g in who.groups if isinstance(g, str) and NAME.fullmatch(g))
    return list(dict.fromkeys(tokens))


# Query path
def query_filter(who):
    """Weaviate filter: allowed_groups contains any of the caller's tokens."""
    return Filter.by_property(PROPERTY).contains_any(caller_tokens(who))


def _property_state(documents, collection) -> str:
    """
    'ok' when the collection has allowed_groups as text[] with field (exact)
    tokenization, 'absent' when it has no such property, 'unsafe' when the
    property exists in another shape (for example auto-created by Weaviate with
    word tokenization, where "eng-team" would also match "team" or "eng").
    Raises whatever Weaviate raises.
    """
    if _has_property.get(collection, 0) > time.monotonic():
        return "ok"
    if not documents.client:
        documents.connect()
    for prop in documents.client.collections.get(collection).config.get().properties:
        if prop.name == PROPERTY:
            if prop.data_type == DataType.TEXT_ARRAY and prop.tokenization == Tokenization.FIELD:
                # Only this answer is cached: 'absent' may stop being true at
                # any moment (docman is another process) and must be re-read.
                _has_property[collection] = time.monotonic() + CACHE_SECONDS
                return "ok"
            return "unsafe"
    return "absent"


def query_kwargs(documents, collection, who):
    """
    Extra keyword arguments for Documents.get_documents():
        {}                  no restriction (feature off, or a collection with
                            no ACL property under RAG_ACL_DEFAULT=public; the
                            caller must call again after the query and discard
                            the results unless the answer is still {})
        {"filters": ...}    restrict the vector query to what the caller may see
        None                nothing in this collection is visible - do not query
    Fails closed: any error while inspecting the collection returns None.
    """
    if not RAG_ACL:
        return {}
    try:
        state = _property_state(documents, collection)
    except Exception as err:
        logger.warning("RAG ACL: unable to inspect collection, denying: %s", type(err).__name__)
        return None
    if state == "ok":
        return {"filters": query_filter(who)}
    if state == "absent" and RAG_ACL_DEFAULT == "public":
        return {}
    if state == "unsafe":
        logger.warning("RAG ACL: %s property is not text[] with field tokenization, denying", PROPERTY)
    return None


def visible_libraries(documents, libraries, who) -> list:
    """The libraries holding at least one chunk the caller may see. Errors hide the library."""
    if not RAG_ACL:
        return libraries
    visible = []
    for name in libraries:
        kwargs = query_kwargs(documents, name, who)
        if kwargs is None:
            continue
        try:
            if kwargs and not documents.client.collections.get(name).query.fetch_objects(limit=1, **kwargs).objects:
                continue
        except Exception as err:
            logger.warning("RAG ACL: unable to query collection, hiding: %s", type(err).__name__)
            continue
        visible.append(name)
    return visible


# Ingest path
def ingest_groups(documents, collection, value):
    """
    Groups to store on a document being ingested into `collection`, or None to
    store no ACL. Validates `value` (see parse_groups), applies RAG_ACL_DEFAULT
    when no groups were given, and makes sure the collection has the property
    with exact-match tokenization before anything is written to it.
    Raises ValueError for bad names, RuntimeError for an unsafe property.
    """
    if not RAG_ACL:
        return None
    groups = parse_groups(value)
    if not groups and RAG_ACL_DEFAULT == "public":
        groups = [PUBLIC]
    if not groups:
        return None
    state = _property_state(documents, collection)
    if state == "unsafe":
        raise RuntimeError(f"RAG ACL: collection has an {PROPERTY} property that is not text[] with field tokenization")
    if state == "absent":
        # Existing objects are untouched; they simply have no value for it.
        documents.client.collections.get(collection).config.add_property(
            Property(name=PROPERTY, data_type=DataType.TEXT_ARRAY, description="Groups allowed to retrieve this chunk",
                     tokenization=Tokenization.FIELD, skip_vectorization=True, vectorize_property_name=False))
    return groups

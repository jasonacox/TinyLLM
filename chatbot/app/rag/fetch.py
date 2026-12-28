"""
Fetch a URL that a user supplied, without letting it reach the server's own network.

Every address a host name resolves to is checked, and the connection is made to the address
that was checked, so redirects, odd IP spellings and DNS answers that change are covered.
Behind an HTTP(S) or SOCKS proxy the proxy looks the name up again and connects, so it should
refuse private addresses too.

Environment variable:
  URL_BLOCK_PRIVATE  Refuse loopback, private and other non-public addresses, and names that only
                     a proxy can resolve (default true). Link-local addresses (169.254.0.0/16 and
                     fe80::/10), which most cloud metadata services use, are always refused.

Author: Jason A. Cox
github.com/jasonacox/TinyLLM
"""
import ipaddress
import os
import socket
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from requests.utils import select_proxy
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.util.connection import create_connection

BLOCK_PRIVATE = os.environ.get("URL_BLOCK_PRIVATE", "true").strip().lower() not in ("false", "0", "no", "off")
TIMEOUT = 10  # seconds to connect, and between reads
NAT64 = ipaddress.ip_network("64:ff9b::/96")


# Not a RequestException: requests and urllib3 would wrap it or take it for a network error
class UrlBlocked(ValueError):
    """The URL leads to an address this server must not fetch"""


def address_allowed(address, block_private=True):
    """True if a user-supplied URL may connect to this IP address"""
    ip = ipaddress.ip_address(address.split("%")[0])
    if ip.version == 6:
        # Judge an IPv6 address that carries an IPv4 address by the IPv4 address
        inner = ip.ipv4_mapped or ip.sixtofour
        if inner is None and ip in NAT64:
            inner = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if inner is not None:
            return address_allowed(str(inner), block_private)
    if ip.is_link_local or ip.is_multicast:
        return False
    # Python counts the old IPv6 site-local range as global
    private = not ip.is_global or ip.is_reserved or getattr(ip, "is_site_local", False)
    return not (private and block_private)


def resolve(host, port):
    """Resolve a host to (address, port) pairs. Raises UrlBlocked if any address is refused."""
    # "10.0.0.1." is the same host to a proxy, but does not resolve here
    infos = socket.getaddrinfo(host.strip("[]").rstrip("."), port, type=socket.SOCK_STREAM)
    for info in infos:
        if not address_allowed(info[4][0], block_private=False):
            raise UrlBlocked(f"{host} is a link-local or multicast address, which cannot be imported.")
        if not address_allowed(info[4][0], BLOCK_PRIVATE):
            raise UrlBlocked(f"{host} is a private or local address. "
                             "Set URL_BLOCK_PRIVATE=false to allow importing from your own network.")
    return [info[4][:2] for info in infos]


class _Checked:
    """Connect only to addresses that resolve() has checked"""
    def _new_conn(self):
        error = OSError(f"{self.host} has no address")
        for address in resolve(self.host, self.port):
            try:
                return create_connection(address, self.timeout, socket_options=self.socket_options)
            except OSError as erro:
                error = erro
        raise error


class _CheckedHTTP(_Checked, HTTPConnection):
    pass


class _CheckedHTTPS(_Checked, HTTPSConnection):
    pass


class _HTTPPool(HTTPConnectionPool):
    ConnectionCls = _CheckedHTTP


class _HTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _CheckedHTTPS


class _CheckedAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": _HTTPPool, "https": _HTTPSPool}

    # Runs for the first request and for every redirect
    def send(self, request, *args, **kwargs):
        parts = urlsplit(request.url)
        if "%" in parts.hostname and ":" not in parts.hostname:
            # A proxy might decode it to another host. Only an IPv6 zone id may have a "%".
            raise requests.exceptions.InvalidURL(f"Invalid host {parts.hostname}")
        if select_proxy(request.url, kwargs.get("proxies")):
            # The proxy makes the connection, so check what the name resolves to here
            try:
                resolve(parts.hostname, parts.port)
            except OSError as erro:
                if BLOCK_PRIVATE:
                    raise UrlBlocked(f"{parts.hostname} could not be checked because only the proxy can resolve it. "
                                     "Set URL_BLOCK_PRIVATE=false to leave that check to the proxy.") from erro
        return super().send(request, *args, **kwargs)


def fetch(url):
    """GET a user-supplied URL. Raises UrlBlocked, or requests.RequestException if it fails."""
    with requests.Session() as session:
        session.mount("http://", _CheckedAdapter())
        session.mount("https://", _CheckedAdapter())
        try:
            return session.get(url, timeout=TIMEOUT)
        except (UrlBlocked, requests.RequestException):
            raise
        except ValueError as erro:  # some malformed URLs and redirects
            raise requests.exceptions.InvalidURL(str(erro)) from erro

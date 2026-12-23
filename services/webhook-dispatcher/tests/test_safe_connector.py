import pytest
from yarl import URL

from fake_internet import OTHER_PUBLIC, PUBLIC, PUBLIC_V6
from safe_connector import is_public, parse_origins


@pytest.mark.parametrize("address", [
    "127.0.0.1", "127.8.8.8", "0.0.0.0", "10.0.0.1", "172.18.0.5", "172.25.0.2", "192.168.1.1", "100.64.0.1",
    "169.254.169.254", "192.0.0.1", "198.18.0.1", "224.0.0.1", "240.0.0.1", "255.255.255.255",
    "::", "::1", "fe80::1", "fe80::1%eth0", "fc00::1", "fd12::1", "fec0::1", "ff02::1", "ff0e::1",
    # IPv4 addresses written inside IPv6 addresses
    "::ffff:127.0.0.1", "::ffff:169.254.169.254", "::127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::",
])
def test_internal_addresses_are_not_public(address):
    assert not is_public(address)


@pytest.mark.parametrize("address", [PUBLIC, OTHER_PUBLIC, PUBLIC_V6, f"::ffff:{PUBLIC}"])
def test_public_addresses(address):
    assert is_public(address)


@pytest.mark.parametrize("text", ["", " ", ","])
def test_no_origin_is_allowed_by_default(text):
    assert parse_origins(text) == frozenset()


def test_origins_are_read_from_a_list():
    assert parse_origins("http://Demo-Website:5000/webhooks, https://hooks.internal") == {
        URL("http://demo-website:5000"), URL("https://hooks.internal"),
    }


@pytest.mark.parametrize("text", ["demo-website", "demo-website:5000", "http://ok:1,demo-website"])
def test_origin_without_a_scheme_stops_the_start(text):
    with pytest.raises(ValueError):
        parse_origins(text)

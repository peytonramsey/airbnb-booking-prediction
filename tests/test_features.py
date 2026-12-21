import polars as pl
import pytest

from airbnb_booking.features import (
    BASTILLE,
    OBERKAMPF,
    haversine_m,
    host_response_tier,
    host_type,
    parse_percent,
    parse_price,
    price_tier,
    shrunk_median,
)


def test_parse_price_strips_dollar_and_commas():
    df = pl.DataFrame({"price": ["$1,250.00", "$49.00", None]})
    out = df.select(parse_price("price")).to_series().to_list()
    assert out == [1250.0, 49.0, None]


def test_parse_percent():
    df = pl.DataFrame({"r": ["100%", "87%", None]})
    assert df.select(parse_percent("r")).to_series().to_list() == [100.0, 87.0, None]


@pytest.mark.parametrize(
    ("price", "tier"),
    [
        (0, "budget"),
        (49.99, "budget"),
        (50, "mid"),
        (99, "mid"),
        (100, "premium"),
        (199.99, "premium"),
        (200, "luxury"),
        (5000, "luxury"),
    ],
)
def test_price_tier_boundaries(price, tier):
    df = pl.DataFrame({"p": [float(price)]})
    assert df.select(price_tier(pl.col("p"))).item() == tier


@pytest.mark.parametrize(
    ("rate", "tier"),
    [(100, "perfect"), (99, "near_perfect"), (90, "near_perfect"), (89.9, "underperforming")],
)
def test_host_response_tier(rate, tier):
    df = pl.DataFrame({"r": [float(rate)]})
    assert df.select(host_response_tier(pl.col("r"))).item() == tier


def test_host_type_bins():
    df = pl.DataFrame({"n": [1, 2, 5, 6, 40, None]})
    out = df.select(host_type(pl.col("n"))).to_series().to_list()
    assert out == ["casual", "semi-pro", "semi-pro", "commercial", "commercial", None]


def test_haversine_zero_and_symmetric():
    assert haversine_m(*OBERKAMPF, *OBERKAMPF) == 0
    d1 = haversine_m(*OBERKAMPF, *BASTILLE)
    d2 = haversine_m(*BASTILLE, *OBERKAMPF)
    assert d1 == pytest.approx(d2)


def test_haversine_known_distance():
    # Oberkampf to Bastille anchors are ~1.5 km apart.
    assert haversine_m(*OBERKAMPF, *BASTILLE) == pytest.approx(1500, rel=0.05)


def test_shrunk_median_limits():
    # No listings -> global median; many listings -> close to the raw median.
    assert shrunk_median(0, 300, 100) == 100
    assert shrunk_median(10_000, 300, 100) == pytest.approx(300, rel=0.01)
    # lambda = 30 listings gives equal weight to raw and global.
    assert shrunk_median(30, 300, 100) == pytest.approx(200)

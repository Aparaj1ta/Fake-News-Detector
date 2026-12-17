"""
Source trust ratings.

Rates a URL by its domain on a 0-100 scale and puts it in one of five levels:

    most_trusted   80-100   fact-checkers, wire services, major outlets, government/academic sites
    trusted        60-79    mainstream outlets and reference sites
    unknown        40-59    anything not in the lists below (NOT the same as untrustworthy)
    low_trust      20-39    social media, blogs and other user-generated content
    least_trusted  0-19     known satire, hoax or conspiracy sites

This is a hand-made starting list. Edit the lists below to match your own judgment.
"""
from urllib.parse import urlparse

TRUST_LEVELS = ["most_trusted", "trusted", "unknown", "low_trust", "least_trusted"]

UNKNOWN_SCORE = 45

# (score, reason, [domains]). A domain also matches all of its subdomains.
_CATEGORIES = [
    (95, "Fact-checking organization", [
        "snopes.com", "factcheck.org", "politifact.com", "fullfact.org",
        "factcheck.afp.com", "altnews.in", "boomlive.in", "factly.in",
        "newschecker.in", "vishvasnews.com", "logicallyfacts.com",
        "leadstories.com", "africacheck.org",
    ]),
    (90, "Major news outlet or wire service", [
        "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "npr.org", "pbs.org",
        "theguardian.com", "nytimes.com", "washingtonpost.com", "wsj.com",
        "bloomberg.com", "ft.com", "economist.com", "aljazeera.com", "dw.com",
        "france24.com", "ptinews.com", "thehindu.com", "thehindubusinessline.com",
        "indianexpress.com", "hindustantimes.com", "ndtv.com", "livemint.com",
        "business-standard.com", "timesofindia.indiatimes.com",
        "nature.com", "science.org", "thelancet.com",
    ]),
    (65, "Mainstream outlet or reference site (check for bias)", [
        "wikipedia.org", "britannica.com", "cnn.com", "nbcnews.com", "cbsnews.com",
        "abcnews.go.com", "usatoday.com", "indiatoday.in", "news18.com",
        "firstpost.com", "scroll.in", "thewire.in", "thequint.com",
        "deccanherald.com", "telegraphindia.com", "theprint.in", "aninews.in",
        "abplive.com", "zeenews.india.com",
    ]),
    (30, "Social media or user-generated content", [
        "facebook.com", "instagram.com", "x.com", "twitter.com", "tiktok.com",
        "reddit.com", "quora.com", "medium.com", "blogspot.com", "wordpress.com",
        "tumblr.com", "pinterest.com", "t.me", "telegram.org", "whatsapp.com",
        "youtube.com", "youtu.be", "substack.com",
    ]),
    (5, "Known satire, hoax or conspiracy site", [
        "theonion.com", "babylonbee.com", "clickhole.com", "thedailymash.co.uk",
        "newsthump.com", "fakingnews.com", "worldnewsdailyreport.com",
        "nationalreport.net", "empirenews.net", "huzlers.com", "yournewswire.com",
        "infowars.com", "naturalnews.com", "beforeitsnews.com",
    ]),
]

# Matched against the end of the hostname (for example "cdc.gov", "iitb.ac.in")
_SUFFIX_RULES = [
    (90, "Government, academic or intergovernmental site",
     [".gov", ".gov.in", ".nic.in", ".mil", ".edu", ".ac.in", ".int"]),
]


def _host(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def _level_for(score: int) -> str:
    if score >= 80:
        return "most_trusted"
    if score >= 60:
        return "trusted"
    if score >= 40:
        return "unknown"
    if score >= 20:
        return "low_trust"
    return "least_trusted"


def classify_url(url: str) -> dict:
    """Returns domain, trust_score, trust_level and trust_reason for a URL."""
    host = _host(url)
    score, reason = UNKNOWN_SCORE, "Not in the trust list (not necessarily unreliable)"

    found = False
    for cat_score, cat_reason, domains in _CATEGORIES:
        if any(host == d or host.endswith("." + d) for d in domains):
            score, reason, found = cat_score, cat_reason, True
            break

    if not found:
        for rule_score, rule_reason, suffixes in _SUFFIX_RULES:
            if any(host.endswith(s) for s in suffixes):
                score, reason = rule_score, rule_reason
                break

    return {
        "domain": host,
        "trust_score": score,
        "trust_level": _level_for(score),
        "trust_reason": reason,
    }

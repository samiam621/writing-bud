"""Run: python test_google_auth.py  — checks the sign-in rules without calling Google.

We swap out _fetch_tokeninfo (the one function that talks to Google) for a
fake, so each case below tests OUR decision logic, not Google's servers.
"""
import urllib.error

from fastapi import HTTPException

import security

security.GOOGLE_CLIENT_ID = "our-client-id"


def status_for(fake_answer, token="tok"):
    """Pretend Google answered `fake_answer`; return the HTTP status we'd send (200 = let in)."""
    def fake_fetch(_token):
        if isinstance(fake_answer, Exception):
            raise fake_answer
        return fake_answer
    security._fetch_tokeninfo = fake_fetch
    try:
        security.verify_google_token(token)
        return 200
    except HTTPException as e:
        return e.status_code


good = {"aud": "our-client-id", "sub": "123", "email": "a@b.c"}
assert status_for(good) == 200
assert security.verify_google_token("tok") == security.User("123", "a@b.c")

assert status_for(good, token="") == 401                              # no token at all
assert status_for(None) == 401                                        # Google: invalid/expired
assert status_for({**good, "aud": "someone-elses-app"}) == 401        # token made for another app
assert status_for({"aud": "our-client-id"}) == 401                    # no account ID
assert status_for(urllib.error.URLError("down")) == 503               # Google unreachable

security.GOOGLE_CLIENT_ID = ""
assert status_for(good) == 503                                        # server not configured: stay closed

# The header parser: only "Bearer <token>" counts.
security.GOOGLE_CLIENT_ID = "our-client-id"
security._fetch_tokeninfo = lambda t: good if t == "tok" else None
assert security.current_user("Bearer tok").id == "123"
for bad in ("tok", "Basic tok", ""):
    try:
        security.current_user(bad)
        raise SystemExit(f"FAIL: {bad!r} got in")
    except HTTPException as e:
        assert e.status_code == 401
print("OK")

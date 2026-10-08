
"""

the ONE file you run to start the whole backend:

    python main.py

Its only job is launching the web server. All the
actual routes live in api.py; all the logic lives in the other files.
"""
import uvicorn


if __name__ == "__main__":

    # "api:app" tells uvicorn: import the `app` object from api.py.
    # host 127.0.0.1 = local only (your machine).
    # reload=True   = auto-restart when you edit a file.
    #
    # In production (Render), don't use this file — set the start command to:
    #     uvicorn api:app --host 0.0.0.0 --port $PORT
    # (0.0.0.0 = accept outside connections; $PORT is assigned by Render.)
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
    
"""Run the backend locally. Render runs `uvicorn api:app --host 0.0.0.0 --port $PORT` instead."""
import uvicorn

if __name__ == "__main__":

    # 127.0.0.1 = only this machine can connect; reload restarts on file edits.
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)

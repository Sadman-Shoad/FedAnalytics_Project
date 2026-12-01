"""FedAnalytics Flask entry point."""
import os
from fedanalytics.api import app

if __name__ == "__main__":
    host=os.getenv("FEDANALYTICS_HOST","127.0.0.1")
    port=int(os.getenv("FEDANALYTICS_PORT","5000"))
    try:
        from waitress import serve
        serve(app,host=host,port=port,threads=8)
    except Exception:
        app.run(host=host,port=port,debug=False,threaded=True)

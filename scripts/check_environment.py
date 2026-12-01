import sys, platform
print("FedAnalytics environment check")
print("Python:",sys.version)
print("Platform:",platform.platform())
if sys.version_info < (3,10) or sys.version_info >= (3,12):
    print("ERROR: Use Python 3.10 or 3.11 for the pinned TensorFlow/Privacy stack.");sys.exit(2)
try:
 import tensorflow as tf; print("TensorFlow:",tf.__version__)
 import tensorflow_privacy; print("TensorFlow Privacy: import OK")
 import flwr; print("Flower:",flwr.__version__)
 import flask; print("Flask:",flask.__version__)
except Exception as e:
 print("Dependency check failed:",repr(e));sys.exit(3)

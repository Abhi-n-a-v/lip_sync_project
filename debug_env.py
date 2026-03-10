import sys
import os

print(f"Executable: {sys.executable}")
print(f"CWD: {os.getcwd()}")
print("Sys Path:")
for p in sys.path:
    print(f"  {p}")

try:
    import numpy
    print(f"Numpy Version: {numpy.__version__}")
    print(f"Numpy File: {numpy.__file__}")
except ImportError as e:
    print(f"Numpy Import Error: {e}")

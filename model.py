"""Public entry for the accepted no-degree neighbourhood-expression model."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from hybrid_v3_next import make_model

def build_model(feature_width=64):
    return make_model(feature_width, 'no_degree')

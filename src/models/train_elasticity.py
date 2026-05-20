from src.models.elasticity import train_elasticity_model
from src.data.loader import load_all
df, _, _ = load_all()
train_elasticity_model(df)

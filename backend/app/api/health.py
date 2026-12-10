"""Health check API router."""
from fastapi import APIRouter
from pydantic import BaseModel
from datetime import datetime
import torch, platform, psutil

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str
    python_version: str
    torch_version: str
    device: str
    cpu_count: int
    ram_gb: float


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check if the backend server is running and return system information."""
    ram = psutil.virtual_memory().total / (1024 ** 3)
    return HealthResponse(
        status         = "healthy",
        version        = "1.0.0",
        timestamp      = datetime.utcnow().isoformat(),
        python_version = platform.python_version(),
        torch_version  = torch.__version__,
        device         = "cpu",
        cpu_count      = psutil.cpu_count(logical=True),
        ram_gb         = round(ram, 2),
    )

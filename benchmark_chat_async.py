import sys
import asyncio
import time
from unittest.mock import MagicMock

# Mock modules
class MockFastAPI:
    def __init__(self, *args, **kwargs):
        pass
    def get(self, *args, **kwargs):
        return lambda f: f
    def post(self, *args, **kwargs):
        return lambda f: f
    def add_middleware(self, *args, **kwargs):
        pass

fastapi_mock = MagicMock()
fastapi_mock.FastAPI = MockFastAPI
fastapi_mock.HTTPException = Exception
sys.modules['fastapi'] = fastapi_mock
sys.modules['fastapi.middleware.cors'] = MagicMock()

pydantic_mock = MagicMock()
class BaseModelMock:
    pass
pydantic_mock.BaseModel = BaseModelMock
pydantic_mock.Field = lambda *args, **kwargs: None
pydantic_mock.confloat = lambda **kwargs: float
pydantic_mock.conint = lambda **kwargs: int
sys.modules['pydantic'] = pydantic_mock

sys.modules['joblib'] = MagicMock()
sys.modules['pandas'] = MagicMock()

ollama_mock = MagicMock()
def mock_chat(*args, **kwargs):
    time.sleep(1) # simulate blocking IO
    return {'message': {'content': 'mock response'}}
ollama_mock.chat = mock_chat
sys.modules['ollama'] = ollama_mock

sys.modules['dotenv'] = MagicMock()

import DiabeDoc

class MockChatRequest:
    query = "test"
    max_length = 100
    context = None

async def run_benchmark():
    start = time.time()
    reqs = [DiabeDoc.chat_with_doctor(MockChatRequest()) for _ in range(5)]
    await asyncio.gather(*reqs)
    end = time.time()
    print(f"Time taken: {end - start:.2f} seconds")

if __name__ == "__main__":
    asyncio.run(run_benchmark())

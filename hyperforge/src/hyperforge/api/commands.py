from hyperforge import openapi
from hyperforge.api.v2 import router


def extract_openapi():
    openapi.extract_openapi_command("arag", "ARAG API", router)

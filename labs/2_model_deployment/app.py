"""Program 2: load once at startup, then serve predictions and a webpage."""
#basically allows users to ue the prediction model
#joblib python library used to save and store ml models
import os
from contextlib import asynccontextmanager #manage application startup and shutdown
from pathlib import Path #filepaths

from fastapi import FastAPI #connection from joblib to uvicorn
from fastapi.responses import FileResponse #html webpage returned
from pydantic import BaseModel, ConfigDict, Field, field_validator

from sms_mlops.common import DEFAULT_MODEL, load_artifact #saved model location , loads the model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail startup clearly if the model is missing or incompatible.
    path = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL))) #used to check custom model path or use default
    app.state.model, app.state.metadata = load_artifact(path) #loads the previously saved model and some additional details 
    yield #completes startup and provides prediction
    del app.state.model #app.state stores application level variables


app = FastAPI(title="SMS Spam Filter", version="1.0.0", lifespan=lifespan)

#input validation
class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")    #reject additional fields
    message: str = Field(min_length=1, max_length=2000, strict=True)  #must be a string of atleast 1 character

    @field_validator("message")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value.strip():    #whitespaces
            raise ValueError("message must contain text")
        return value.strip()
#prevents the reach of unwanted data to our model

class PredictionResponse(BaseModel):
    label: str
    model_version:      #what we have predicted the label and the model version 


@app.get("/", include_in_schema=False)
def webpage():
    return FileResponse(Path(__file__).with_name("index.html"))    #creats the homepage end point and displays our web app


@app.get("/health")
def health():
    return {"status": "ready", "model_version": app.state.metadata["model_version"]}    #readiness


@app.post("/predict", response_model=PredictionResponse)    #send data to the server and predict performs prediction and the expected respone structure
def predict(request: PredictionRequest):           #sms message that we send
    label = app.state.model.predict([request.message])[0]     #access model,perfom prediction sends sms,records the first prediction
    # Do not log SMS contents. This demo also does not store user messages.
    return PredictionResponse(label=str(label), model_version=app.state.metadata["model_version"])   #returns it to the user

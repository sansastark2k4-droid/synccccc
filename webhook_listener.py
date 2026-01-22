from fastapi import FastAPI, Request
import uvicorn
import logging

# This server will listen on port 9000
app = FastAPI()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Webhook_Listener")

@app.post("/receive-result")
async def receive_webhook(request: Request):
    data = await request.json()
    logger.info("\n" + "="*40)
    logger.info(" RECEIVED WEBHOOK RESULT ")
    logger.info("="*40)
    logger.info(data)
    logger.info("="*40 + "\n")
    return {"status": "received"}

if __name__ == "__main__":
    print("Webhook listener running on http://127.0.0.1:5000")
    uvicorn.run(app, host="127.0.0.1", port=5000)

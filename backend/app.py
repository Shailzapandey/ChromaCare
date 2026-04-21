from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from monk_module import get_monk_category
from vision_module import extract_skin_tone, analyze_skin_texture
from recommender_module import load_product_catalog, generate_routine

app = FastAPI(title="ChromaCare V2.2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    load_product_catalog()


@app.post("/api/recommend")
async def get_recommendations_api(image: UploadFile = File(...), preferences: str = Form(...)):
    try:
        image_bytes = await image.read()

        # Computer Vision
        real_user_hex = extract_skin_tone(image_bytes)
        texture_result = analyze_skin_texture(image_bytes)  # NEW

        # Classification
        monk_label, monk_hex = get_monk_category(real_user_hex)

        # Expert System Routine Generation
        routine = generate_routine(monk_label, texture_result, preferences)

        return {
            "status": "success",
            "extracted_features": {
                "detected_skin_tone_hex": f"#{real_user_hex}",
                "monk_scale_level": monk_label,
                "texture_analysis": texture_result,
                "inferred_intent": preferences
            },
            "routine": routine
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)

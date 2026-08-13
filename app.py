import os
import json
import re
from PIL import Image
from dotenv import load_dotenv
from google import genai
from flask import Flask, request, render_template

# Load environment variables
load_dotenv()

# Get API key
API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY not found. Make sure your .env file exists."
    )

# Initialize Gemini
client = genai.Client(api_key=API_KEY)

# Flask app
app = Flask(__name__)


# Generate medical description from image
def gen_image(prompt, image):
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=[
            prompt,
            image
        ]
    )

    return response.text


# Validate whether the request is medical-related
def validate(validation_prompt):
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=validation_prompt
    )

    return response.text.strip()


# Main route
@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        image_prompt = """
        Generate a detailed description of the given medical image.
        Identify visible features, abnormalities, or relevant medical information present in the image.
        Do not make a definitive diagnosis.

        If the image appears to contain a medicine package or medicine, identify the visible medicine name and provide general information about it.

        Output format requirement:
        Return only a single valid JSON object with the following structure:
        {
          "summary": "Short (1-2 sentence) overview of the image",
          "findings": ["bullet-style findings, each as a string"],
          "medications": [
            {
              "name": "medicine name if visible, or empty string",
              "visible_text": "text read from the packaging if any",
              "general_info": "brief non-diagnostic information about the medicine"
            }
          ],
          "disclaimer": "A short disclaimer advising consultation with a qualified medical professional"
        }
        Do not add any extra commentary or metadata outside the JSON. Keep entries concise and factual.
        """

        uploaded_file = request.files.get("file")

        if not uploaded_file:
            return render_template(
                "index.html",
                response_text="Please upload an image."
            )

        try:
            image = Image.open(uploaded_file)

            # Ask Gemini about the image
            response_text = gen_image(
                image_prompt,
                image
            )

            # Try to parse JSON response and pass structured data to the template.
            def extract_json(text):
                # Remove markdown code fences like ```json or ```
                cleaned = re.sub(r'```(?:json)?', '', text, flags=re.IGNORECASE).strip()

                # Attempt to extract the first {...} JSON object
                m = re.search(r'\{[\s\S]*\}', cleaned)
                if m:
                    candidate = m.group(0)
                    try:
                        return json.loads(candidate)
                    except Exception:
                        pass

                # Attempt to extract a JSON array if present
                m = re.search(r'\[[\s\S]*\]', cleaned)
                if m:
                    candidate = m.group(0)
                    try:
                        return json.loads(candidate)
                    except Exception:
                        pass

                # Final attempt: try to load the cleaned full text
                try:
                    return json.loads(cleaned)
                except Exception:
                    return None

            parsed = extract_json(response_text)
            if parsed is not None:
                # Ensure keys exist to avoid template errors
                if isinstance(parsed, dict):
                    parsed.setdefault("summary", "")
                    parsed.setdefault("findings", [])
                    parsed.setdefault("medications", [])
                    parsed.setdefault("disclaimer", "")
                else:
                    # If the top-level JSON is not an object, wrap it for template safety
                    parsed = {
                        "summary": "",
                        "findings": parsed if isinstance(parsed, list) else [],
                        "medications": [],
                        "disclaimer": ""
                    }

                return render_template("index.html", response_json=parsed)

            # Fallback: normalize excessive blank lines and whitespace and show as preformatted text
            formatted = re.sub(r'\n\s*\n+', '\n\n', response_text).strip()
            return render_template("index.html", response_text=formatted)

        except Exception as e:

            print("ERROR:", e)

            return render_template(
                "index.html",
                response_text=f"Error processing image: {str(e)}"
            )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
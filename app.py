from flask import Flask, request, jsonify
from gemini_loader import get_chat_model
from langchain.prompts import ChatPromptTemplate
from prompts import *
from PyPDF2 import PdfReader
from flask_cors import CORS
import os
from io import BytesIO
import json
import re
import socket
import ipaddress
from urllib.parse import urlparse
import requests
from env_loader import get_client_id

app = Flask(__name__)
CORS(app)
chatbot = get_chat_model()

# --- the user's own AI: requests carrying X-AI-* headers go to their OpenAI-compatible endpoint ---

class AIError(Exception):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status

@app.errorhandler(AIError)
def ai_error(error):
    return jsonify({"error": str(error)}), error.status

def private_endpoints_allowed():
    return os.environ.get("ALLOW_PRIVATE_AI_ENDPOINTS") == "true"

# whether this server may call localhost, so the settings panel only offers Ollama and vLLM where they can work
@app.route("/ai-local")
def ai_local():
    return jsonify({"allowed": private_endpoints_allowed()})

def check_endpoint(url):
    host = urlparse(url).hostname
    if urlparse(url).scheme not in ("http", "https") or not host:
        raise AIError("The endpoint must be an http:// or https:// URL.", 400)
    if private_endpoints_allowed():
        return
    # users pick the address, so without this anyone could make the server call its own private network
    # shortcut: resolved once, so DNS rebinding can slip past; pin the IP if this ever faces abuse
    try:
        addresses = {info[4][0].split("%")[0] for info in socket.getaddrinfo(host, None)}
    except socket.gaierror:
        raise AIError(f"Couldn't find the host {host}.", 400)
    if not all(ipaddress.ip_address(a).is_global for a in addresses):
        raise AIError("This RaDAR server can't reach private addresses like localhost. Run RaDAR's server on "
                      "your own machine with ALLOW_PRIVATE_AI_ENDPOINTS=true in its .env, or give your model a public URL.", 400)

def call_ai(method, path, timeout=15, **kwargs):
    endpoint = request.headers["X-AI-Endpoint"].rstrip("/")
    check_endpoint(endpoint)
    key = request.headers.get("X-AI-Key", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    if urlparse(endpoint).hostname.endswith("anthropic.com"):
        # Anthropic's own routes (like /models) take the key in x-api-key
        headers |= {"x-api-key": key, "anthropic-version": "2023-06-01"}
    try:
        # no redirects: one could lead past check_endpoint
        response = requests.request(method, endpoint + path, headers=headers, timeout=timeout, allow_redirects=False, **kwargs)
    except requests.RequestException:
        raise AIError(f"Couldn't reach {endpoint}. Is it running, and can RaDAR's server reach it?")
    if response.status_code in (401, 403):
        raise AIError("Your AI provider rejected the API key.")
    if not response.ok:
        raise AIError(f"Your AI provider answered {response.status_code}: {response.text[:300]}")
    try:
        return response.json()
    except ValueError:
        raise AIError("That endpoint didn't answer like an OpenAI-compatible API.")

def ask(prompt):
    if "X-AI-Endpoint" not in request.headers:
        return chatbot.generate_content(contents=prompt).text
    body = {"model": request.headers.get("X-AI-Model", ""), "messages": [{"role": "user", "content": prompt}]}
    if urlparse(request.headers["X-AI-Endpoint"]).hostname.endswith("anthropic.com"):
        body["max_tokens"] = 8192  # Claude needs a cap; OpenAI's newer models reject this field
    try:
        text = call_ai("POST", "/chat/completions", timeout=300, json=body)["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise AIError("Your AI's reply had no message in it.")
    # reasoning models (deepseek-r1, qwen3) put their thinking before the answer
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

@app.route("/ai-models")
def ai_models():
    if "X-AI-Endpoint" not in request.headers:
        return jsonify({"error": "No endpoint given"}), 400
    data = call_ai("GET", "/models")
    # Gemini prefixes its ids with "models/"
    return jsonify({"models": sorted(m["id"].removeprefix("models/") for m in data.get("data", []) if "id" in m)})

def parse_json(text):
    # model replies come fenced (```json ... ```) or bare, sometimes with prose around them
    text = text.strip().strip("`").removeprefix("json").strip()
    # strict=False: the model sometimes puts raw newlines inside string values
    try:
        data = json.loads(text, strict=False)
    except json.JSONDecodeError:
        data = json.loads(text[text.find("{"):text.rfind("}") + 1], strict=False)
    # prompts ask for "stringified json", which sometimes arrives encoded twice
    return json.loads(data, strict=False) if isinstance(data, str) else data

@app.route("/generate-embeddings", methods=["POST"])
def generate_embeddings():
    # if "resume" not in request.files:
    #     return jsonify({"error": "No resume file provided"}), 400

    # resume_file = request.files["resume"]
    # resume_text = extract_text_from_pdf(resume_file)  # Function to extract text from PDF

    # # Generate embeddings using Gemini 2.0 Flash
    # embeddings = llm_client.generate_embeddings(resume_text)
    # return jsonify({"embeddings": embeddings})
    pass

@app.route("/process-job-description", methods=["POST"])
def process_job_description():

    data = request.get_json()

    if "jd" not in data:
        return jsonify({"error": "No job description provided"}), 400

    job_description_text = data["jd"]
    
    prompt = JOB_TITLE_EXTRACTION_TEMPLATE.format(job_description=job_description_text)
    # the model sometimes still decorates its answer; the title is used as a label everywhere
    job_title = ask(prompt).strip().splitlines()[0].strip(" *\"'.")
    prompt = COMPANY_NAME_EXTRACTION_TEMPLATE.format(job_description=job_description_text)
    company_name = ask(prompt).strip()
    prompt = KEYWORD_EXTRACTION_TEMPLATE.format(position=job_title, company=company_name, job_description=job_description_text)
    keywords = ask(prompt)
    prompt = TO_BE_NOTED_EXTRACTION_TEMPLATE.format(position=job_title, company=company_name, job_description=job_description_text)
    notes = ask(prompt)
    
    try:
        keywords = parse_json(keywords)
        notes = parse_json(notes)
        special_requirements = notes["special_requirements"] if "special_requirements" in notes else None
        salary_bracket = notes["salary_bracket"] if "salary_bracket" in notes else None
        experience_level = notes["experience_level"] if "experience_level" in notes else None
        visa_sponsorship = notes["visa_sponsorship"] if "visa_sponsorship" in notes else None
        location = notes["location"] if "location" in notes else None
        team_name = notes["team_name"] if "team_name" in notes else None
        if "benefits" in notes  and notes["benefits"]:
            benefits = notes["benefits"]
            benefits = benefits.split(";")
        else:
            benefits = None
        if "other_noteworthy_details" in notes and notes["other_noteworthy_details"]:
            other_noteworthy_details = notes["other_noteworthy_details"] 
            other_noteworthy_details = other_noteworthy_details.split(";")
        else:
            other_noteworthy_details = None
        return jsonify({
            "title": job_title,
            "company": company_name,
            "keywords": keywords,
            "salary_bracket": salary_bracket,
            "experience_level": experience_level,
            "visa_sponsorship": visa_sponsorship,
            "team_name": team_name,
            "location": location,
            "special_requirements": special_requirements,
            "benefits": benefits,
            "notes": other_noteworthy_details,
        })
    except Exception as error:
        print("Responses after job description processing:")
        print(job_title, company_name, keywords, notes)
        return jsonify({"error": "Error processing job description: "+str(error)}), 400

@app.route('/get-resume-alignment-score', methods=["POST"])
def get_resume_alignment_score():
    if "resume" not in request.form:
        return jsonify({"error": "No resume provided"}), 400
    elif "jd" not in request.form:
        return jsonify({"error": "No job description provided"}), 400
    elif "position" not in request.form:
        return jsonify({"error": "Job description not processed to get job title"}), 400
    elif "company" not in request.form:
        return jsonify({"error": "Job description not processed to get company name"}), 400
    
    resume_text = request.form.get("resume")
    jd = request.form.get("jd")
    position = request.form.get("position")
    company = request.form.get("company")
    prompt = ALIGNMENT_SCORE_TEMPLATE.format(position=position, company=company, job_description=jd, resume=resume_text)
    alignment_score = ask(prompt).strip()
    # print(alignment_score)
    return jsonify({"alignment_score": alignment_score})

@app.route('/get-company-domain', methods=["POST"])
def get_company_domain():
    try:
        data = request.get_json()
        if "company" not in data:
            return jsonify({"error": "Company not provided"}), 400
        prompt = COMPANY_DOMAIN_EXTRACTION_TEMPLATE.format(company=data["company"])
        domain = ask(prompt).strip()
        return jsonify({"domain": domain})
    except AIError:
        raise
    except Exception as error:
        print(f"Company domain extraction error: {error}")
        return error, 500

@app.route('/get-company-values', methods=["POST"])
def get_company_values():

    data = request.get_json()

    if "company" not in data:
        return jsonify({"error": "Company not provided"}), 400
    if "job_title" not in data:
        return jsonify({"error": "Job title not provided"}), 400

    company = data["company"].strip()
    position = data["job_title"].strip()

    prompt = COMPANY_VALUES_GENERATION_TEMPLATE.format(company=company, position=position)
    values_data = ask(prompt)
    values_data = parse_json(values_data)

    return jsonify(values_data)

@app.route("/summarize-resume", methods=["POST"])
def summarize_resume():

    # print("Recieved resume for summarisation")
    resume_text = request.form.get("resume")
    prompt = SUMMARISE_RESUME_TEMPLATE.format(resume=resume_text)
    summary = ask(prompt)
    summary = parse_json(summary)
    # print(summary.text)
    return jsonify({"summary": summary})

@app.route("/improve-resume", methods=["POST"])
def improve_resume():

    resume_text = request.form.get("resume")
    # print("Recieved resume for improvement analysis")
    prompt = GENERAL_RESUME_IMPROVEMENT_TEMPLATE.format(resume=resume_text)
    improvements = ask(prompt)
    # improvements = improvements.replace("```", "")
    # improvements = improvements.replace("]", "")
    improvements = parse_json(improvements)
    # improvements = [i.replace("\"", "") for i in improvements]
    return jsonify({"improvements": improvements})

@app.route("/generate-cover-letter", methods=["POST"])
def generate_cover_letter():

    # data = request.get_json()

    if "resume" not in request.form:
        return jsonify({"error": "No resume provided"}), 400
    elif "jd" not in request.form:
        return jsonify({"error": "No job description provided"}), 400
    elif "position" not in request.form:
        return jsonify({"error": "Job description not processed to get job title"}), 400
    elif "company" not in request.form:
        return jsonify({"error": "Job description not processed to get company name"}), 400
    
    if "context" not in request.form:
        context = ""
    else:
        context = request.form.get("context")
    
    resume_text = request.form.get("resume")
    jd = request.form.get("jd")
    position = request.form.get("position")
    company = request.form.get("company")

    prompt = COVER_LETTER_GENERATION_TEMPLATE.format(position=position, company=company, job_description=jd, resume=resume_text, context=context)
    # print(prompt)
    cover_letter_json = ask(prompt)
    cover_letter = parse_json(cover_letter_json)
    # print(cover_letter)

    prompt = COVER_LETTER_IMPROVEMENT_TEMPLATE.format(position=position, company=company, job_description=jd, resume=resume_text, cover_letter=cover_letter)
    improvements = ask(prompt)
    improvements = improvements.split(";")
    return jsonify({"cover_letter": cover_letter, "improvements": improvements})

@app.route("/generate-additional-msg", methods=["POST"])
def generate_additional_msg():

    # data = request.get_json()

    if "resume" not in request.form:
        return jsonify({"error": "No resume provided"}), 400
    elif "jd" not in request.form:
        return jsonify({"error": "No job description provided"}), 400
    elif "position" not in request.form:
        return jsonify({"error": "Job description not processed to get job title"}), 400
    elif "company" not in request.form:
        return jsonify({"error": "Job description not processed to get company name"}), 400
    
    if "context" not in request.form:
        context = ""
    else:
        context = request.form.get("context")
    
    resume_text = request.form.get("resume")
    # jd = data["jd"]
    jd = request.form.get("jd")
    # position = data["position"]
    position = request.form.get("position")
    # company = data["company"]
    company = request.form.get("company")

    prompt = ADDITIONAL_MSG_GENERATION_TEMPLATE.format(position=position, company=company, job_description=jd, resume=resume_text, context=context)
    # print(prompt)
    additional_msg = ask(prompt)

    prompt = ADDITIONAL_MSG_IMPROVEMENT_TEMPLATE.format(position=position, company=company, job_description=jd, resume=resume_text, additional_msg=additional_msg)
    improvements = ask(prompt)
    improvements = improvements.split(",")
    return jsonify({"additional_msg": additional_msg, "improvements": improvements})

def get_resume_text(resume):
    pdf_reader = PdfReader(BytesIO(resume.read()))
    text = ""
    # print(pdf_reader.metadata)
    for page_num, page in enumerate(pdf_reader.pages):
        text += f"\n ======= Page {page_num+1} ====== \n" + page.extract_text()
    return text

@app.route('/get-resume-text', methods=["POST"])
def resume_parser():
    if "resume" not in request.files:
        return jsonify({"error": "No resume provided"}), 400
    resume = request.files['resume']
    return get_resume_text(resume)

@app.route('/get-apply-data')
def get_apply_data():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(current_dir, 'data', 'apply_portals.json')
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

@app.route('/get-logo-client-id')
def get_logo_client_id():
    return get_client_id()

@app.route('/hello-server')
def start_to_run():
    return "The server has started!", 200

@app.route('/')
def index():
    return "🟢 RaDAR Online!", 200

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=os.environ['PORT'])
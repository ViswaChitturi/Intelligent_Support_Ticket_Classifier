# 1. Start from an official Python 3.10 image
FROM python:3.10-slim

# 2. Set the "working directory" inside the container
WORKDIR /code

# 3. Copy just the requirements file first
COPY requirements.txt .

# 4. Install all Python libraries
RUN pip install --no-cache-dir -r requirements.txt

# 5. Download the spaCy model
RUN python -m spacy download en_core_web_sm

# 6. Copy application code and models into the container
COPY ./app /code/app
COPY ./models /code/models

# 7. Expose port 8000
EXPOSE 8000

# 8. Define the command to run your app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
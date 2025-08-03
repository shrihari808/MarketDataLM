# Use an official Python runtime as a parent image
FROM python:3.10-slim-buster

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container at /app
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code into the container at /app
COPY . .

# Expose port 8000 (or the port your app listens on)
# We'll configure Uvicorn to listen on 8000 inside the container.
EXPOSE 8000

# Command to run the application
# Use 0.0.0.0 to make the server accessible from outside the container
# Use --host 0.0.0.0 and --port 8000 to ensure Uvicorn binds correctly
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

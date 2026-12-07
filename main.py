from app.rag import process_question
from openai import APITimeoutError, APIConnectionError, RateLimitError
import openai
import uuid
import logging
logging.basicConfig(filename="gym_faq.log", encoding="utf-8",  level=logging.INFO)
logging.getLogger("httpx2").setLevel(logging.WARNING)

while True:
    question = input("Question: ")
    if not question.strip():
        print(ValueError("Enter your question please"))
        continue
    try:
        request_id = str(uuid.uuid4())
        request_record = process_question(question, request_id)
        logging.info(request_record)
        print(request_record["answer"])

    except APITimeoutError as error:
        type_error = type(error).__name__
        error_record = {
            "event": "question_failed",
            "error_type": type_error,
            "request_id" : request_id
        }
        logging.error(error_record)
        print("The AI service took too long to respond. Please try again.")
        continue
    except APIConnectionError as error:
        type_error = type(error).__name__
        error_record = {
            "event": "question_failed",
            "error_type": type_error,
            "request_id" : request_id
        }
        logging.error(error_record)
        print("The AI service couldn't be reached. Please try again.")
        continue
    except RateLimitError as error:
        type_error = type(error).__name__
        error_record = {
            "event": "question_failed",
            "error_type": type_error,
            "request_id" : request_id
        }
        logging.error(error_record)
        print("The AI service hit a usage limit. Please try again later.")
        continue
    except openai.InternalServerError as error:
        type_error = type(error).__name__
        error_record = {
            "event": "question_failed",
            "error_type": type_error,
            "request_id" : request_id
        }
        logging.error(error_record)
        
        print("The AI service had a temporary server error. Please try again later.")
    except Exception as error:
        print("Something went wrong, try again.")
        type_error = type(error).__name__
        error_record = {
            "event": "question_failed",
            "error_type": type_error,
            "request_id" : request_id
        }
        logging.exception(error_record)


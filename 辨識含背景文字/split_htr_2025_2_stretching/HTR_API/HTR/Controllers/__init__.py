import os
import uuid
import logging
from HTR import app
from flask import request, jsonify
from flask_classful import FlaskView, route
from HTR.Controllers.HTRController import HTR
from collections import OrderedDict

HTR.get_instance()


class HTRService(FlaskView):
    def __init__(self):
        pass

    @route(f'/recognize', methods=['POST'])
    def recognize(self):
        try:
            data = request.get_json()
            folder_path = data.get('folder_path')
            logging.info("folder_path: %s", folder_path)
            if not folder_path or not os.path.exists(folder_path):
                json_response = OrderedDict({
                    "error_code": 1,
                    "predictions": None,
                    "message": "error path"
                })
                return jsonify(json_response), 400

            recognizer = HTR.get_instance(folder_path)
            evaluations, predictions = recognizer.recognize(folder_path)
            first_classes = [pred['predicts'][1]['class'] for pred in predictions]
            result_string = ''.join(first_classes)

            save_dir = "./output"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)

            folder_name = os.path.basename(folder_path)
            txt_filename = os.path.join(save_dir, f"{folder_name}.txt")
            with open(txt_filename, 'w', encoding='utf-8') as f:
                f.write(result_string)
            logging.info("Result written to : %s", txt_filename)

            json_response = OrderedDict({
                "error_code": 0,
                "predictions": result_string,
                "message": f"Result written to {txt_filename}"
            })
            return jsonify(json_response)
        except Exception as e:
            logging.error("An unknown error occurred: %s, error type: %s, error reason: %s", e, type(e).__name__,
                          str(e))
            json_response = OrderedDict({
                "error_code": 2,
                "predictions": None,
                "message": "Unknown error occurred"
            })
            return jsonify(json_response), 500


HTRService.register(app, route_base='/')

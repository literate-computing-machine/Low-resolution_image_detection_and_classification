import os
import shutil
import uuid
import logging
from SPLIT import app
from flask import request, jsonify
from flask_classful import FlaskView, route
from SPLIT.Controllers.SplitController import Split
from collections import OrderedDict


class SplitService(FlaskView):
    def __init__(self):
        pass

    @route('/transform', methods=['POST'])
    def transform(self):
        f = request.files['image']
        folder_name = os.path.normpath(f.filename)
        image_id = str(uuid.uuid4())
        filename = f'{image_id}.jpg'
        if not os.path.exists('save'):
            os.makedirs('save')
        if not os.path.exists('server_output'):
            os.makedirs('server_output')

        # 儲存上傳檔案
        save_path = os.path.join("save", filename)
        f.save(save_path)

        splitter = Split(save_path)

        try:
            transformed_image = splitter.transforming("server_output/", image_id)

            # 若 transform 失敗則直接回傳錯誤，不建立 output_path 資料夾
            if transformed_image is not True:
                error_code = transformed_image.json["error_code"]
                json_response = OrderedDict({
                    "error_code": error_code,
                    "id": image_id,
                    "path": None
                })
                return jsonify(json_response)

            # 只有轉換成功後才建立 output_path 資料夾
            output_path = os.path.join("split_opt", folder_name)
            print(output_path)
            if not os.path.exists(output_path):
                os.makedirs(output_path)

            file_path = os.path.join("server_output", f"{image_id}.jpg")
            try:
                split_result = splitter.splitting(file_path, output_path)
                if isinstance(split_result, str):
                    json_response = OrderedDict({
                        "error_code": 0,
                        "id": image_id,
                        "path": split_result
                    })
                else:
                    json_response = OrderedDict({
                        "error_code": split_result,
                        "id": image_id,
                        "path": None
                    })
                return jsonify(json_response)
            except Exception as e:
                logging.error("An unknown error occurred: %s", e)
                json_response = OrderedDict({
                    "error_code": 8,
                    "id": image_id,
                    "path": None
                })
                return jsonify(json_response)
        except Exception as e:
            logging.error("An unknown error occurred: %s", e)
            json_response = OrderedDict({
                "error_code": 8,
                "id": image_id,
                "path": None
            })
            return jsonify(json_response)


SplitService.register(app, route_base='/')


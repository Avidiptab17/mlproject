import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.exception import CustomException
from src.logger import logging


class TrainPipeline:

    def __init__(self):
        pass

    def run_pipeline(self):
        try:
            logging.info("Training pipeline started")

            # Step 1: Data Ingestion
            data_ingestion = DataIngestion()

            train_data_path, test_data_path = (
                data_ingestion.initiate_data_ingestion()
            )

            logging.info("Data ingestion completed")

            # Step 2: Data Transformation
            data_transformation = DataTransformation()

            train_arr, test_arr, preprocessor_path = (
                data_transformation.initiate_data_transformation(
                    train_data_path,
                    test_data_path
                )
            )

            logging.info("Data transformation completed")

            # Step 3: Model Training
            model_trainer = ModelTrainer()

            r2_square = model_trainer.initiate_model_trainer(
                train_arr,
                test_arr
            )

            logging.info("Model training completed")

            print("Training completed successfully!")
            print("R2 Score:", r2_square)
            print("Preprocessor saved at:", preprocessor_path)
            print("Model saved at: artifacts/model.pkl")

            return r2_square

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":

    pipeline = TrainPipeline()
    pipeline.run_pipeline()
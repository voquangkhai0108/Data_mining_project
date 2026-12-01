
package implement_model;

import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.classifiers.rules.ZeroR;
import weka.core.SerializationHelper;
import weka.classifiers.Evaluation;

import java.io.File;
import java.io.BufferedWriter;
import java.io.FileWriter;

public class ZeroRModel {

    public static void main(String[] args) {
        try {
            // Load training dataset
            Instances trainData =
                DataSource.read("dataset/train_discretized.arff");

            // Load testing dataset
            Instances testData =
                DataSource.read("dataset/test_discretized.arff");

            runModel(
                trainData,
                testData,
                "models/zeror.model",
                "results/original_model/ZeroR_predictions.csv"
            );

        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    public static Evaluation runModel(
            Instances trainData,
            Instances testData,
            String modelPath,
            String csvPath) throws Exception {

        // Set target attribute
        trainData.setClassIndex(trainData.numAttributes() - 1);
        testData.setClassIndex(testData.numAttributes() - 1);

        if (!trainData.classAttribute().isNominal()) {
            throw new Exception("Target attribute must be nominal.");
        }

        if (trainData.numInstances() == 0) {
            throw new Exception("Training dataset is empty.");
        }

        if (testData.numInstances() == 0) {
            throw new Exception("Testing dataset is empty.");
        }

        if (!trainData.equalHeaders(testData)) {
            throw new Exception(
                "Training and testing headers do not match!"
            );
        }

        // Create ZeroR model
        ZeroR model = new ZeroR();

        // Train model
        System.out.println("Training ZeroR...");

        long start = System.nanoTime();
        model.buildClassifier(trainData);
        long end = System.nanoTime();

        double trainingTime = (end - start) / 1_000_000.0;

        System.out.println("Training completed!");

        System.out.printf(
            "Training time: %.3f ms%n",
            trainingTime
        );

        // Display model
        System.out.println("\nZeroR Model:");
        System.out.println(model.toString());

        // Save model
        File modelFile = new File(modelPath);

        if (modelFile.getParentFile() != null) {
            modelFile.getParentFile().mkdirs();
        }

        SerializationHelper.write(modelPath, model);

        // Make predictions
        double[] predictions =
            new double[testData.numInstances()];

        long predictStart = System.nanoTime();

        for (int i = 0; i < testData.numInstances(); i++) {
            predictions[i] =
                model.classifyInstance(testData.instance(i));
        }

        long predictEnd = System.nanoTime();

        double predictionTime =
            (predictEnd - predictStart) / 1_000_000.0;

        // Export predictions to CSV
        File csvFile = new File(csvPath);

        if (csvFile.getParentFile() != null) {
            csvFile.getParentFile().mkdirs();
        }

        try (BufferedWriter writer = new BufferedWriter(
                new FileWriter(csvPath))) {

            writer.write("Actual,Predicted,Correct\n");

            for (int i = 0; i < testData.numInstances(); i++) {

                String predictedLabel =
                    testData.classAttribute().value(
                        (int) predictions[i]
                    );

                String actualLabel =
                    testData.classAttribute().value(
                        (int) testData.instance(i).classValue()
                    );

                boolean correct =
                    predictedLabel.equals(actualLabel);

                writer.write(
                    actualLabel + "," +
                    predictedLabel + "," +
                    correct + "\n"
                );
            }
        }

        System.out.println("Predictions exported successfully.");

        System.out.printf(
            "Prediction time: %.3f ms%n",
            predictionTime
        );

        // Evaluation
        Evaluation evaluation = new Evaluation(trainData);

        evaluation.evaluateModel(model, testData);

        System.out.println("\nEvaluation Results:");
        System.out.println(evaluation.toSummaryString());
        System.out.println(evaluation.toClassDetailsString());
        System.out.println(evaluation.toMatrixString());

        return evaluation;
    }
}

package implement_model;

import weka.classifiers.trees.J48;
import weka.core.SerializationHelper;

public class LoadModel {
    public static void main(String[] args) {
        // Load and display the J48 model
        try {
            J48 model = (J48)
                SerializationHelper.read(
                    "models/original_model/j48.model"
                );

            System.out.println(
                "J48 Model loaded successfully!"
            );

            System.out.println(model);

        } catch (Exception e) {
            e.printStackTrace();
        }

        // Load and display the Naive Bayes model
        try {
            weka.classifiers.bayes.NaiveBayes model = (weka.classifiers.bayes.NaiveBayes)
                SerializationHelper.read(
                    "models/original_model/naive_bayes.model"
                );

            System.out.println(
                "Naive Bayes Model loaded successfully!"
            );

            System.out.println(model);

        } catch (Exception e) {
            e.printStackTrace();
        }

        // Load and display the Random Forest model
        try {
            weka.classifiers.trees.RandomForest model = (weka.classifiers.trees.RandomForest)
                SerializationHelper.read(
                    "models/original_model/random_forest.model"
                );

            System.out.println(
                "Random Forest Model loaded successfully!"
            );

            System.out.println(model);

        } catch (Exception e) {
            e.printStackTrace();
        }

        // Load and display the Logistic Regression model
        try {
            weka.classifiers.functions.Logistic model = (weka.classifiers.functions.Logistic)
                SerializationHelper.read(
                    "models/original_model/logistic.model"
                );

            System.out.println(
                "Logistic Regression Model loaded successfully!"
            );

            System.out.println(model);

        } catch (Exception e) {
            e.printStackTrace();
        }

        // Load and display the ZeroR model
        try {
            weka.classifiers.rules.ZeroR model = (weka.classifiers.rules.ZeroR)
                SerializationHelper.read(
                    "models/original_model/zeror.model"
                );

            System.out.println(
                "ZeroR Model loaded successfully!"
            );

            System.out.println(model);

        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}
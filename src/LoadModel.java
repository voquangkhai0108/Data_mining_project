import weka.classifiers.trees.J48;
import weka.core.SerializationHelper;

public class LoadModel {
    public static void main(String[] args) {
        try {
            J48 model = (J48)
                SerializationHelper.read(
                    "models/j48.model"
                );

            System.out.println(
                "Model loaded successfully!"
            );

            System.out.println(model);

        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}
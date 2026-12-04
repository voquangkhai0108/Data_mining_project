package improve_model;


import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.attributeSelection.InfoGainAttributeEval;

public class InformationGain {

    public static void main(String[] args) throws Exception {

        Instances train = DataSource.read("dataset/train.arff");
        train.setClassIndex(train.numAttributes() - 1);

        InfoGainAttributeEval evaluator =
                new InfoGainAttributeEval();

        evaluator.buildEvaluator(train);

        System.out.println("Feature          Information Gain");

        for (int i = 0; i < train.numAttributes() - 1; i++) {

            double score = evaluator.evaluateAttribute(i);

            System.out.printf(
                "%-25s %.6f%n",
                train.attribute(i).name(),
                score
            );
        }
    }
}

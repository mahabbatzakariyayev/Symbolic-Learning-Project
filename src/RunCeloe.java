import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.Collectors;

import org.dllearner.algorithms.celoe.CELOE;
import org.dllearner.cli.CLI;
import org.semanticweb.HermiT.ReasonerFactory;
import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.manchestersyntax.renderer.ManchesterOWLSyntaxOWLObjectRendererImpl;
import org.semanticweb.owlapi.model.AxiomType;
import org.semanticweb.owlapi.model.OWLClassAssertionAxiom;
import org.semanticweb.owlapi.model.OWLClassExpression;
import org.semanticweb.owlapi.model.OWLNamedIndividual;
import org.semanticweb.owlapi.model.OWLNaryBooleanClassExpression;
import org.semanticweb.owlapi.model.OWLObjectIntersectionOf;
import org.semanticweb.owlapi.model.OWLObjectUnionOf;
import org.semanticweb.owlapi.model.OWLOntology;
import org.semanticweb.owlapi.model.OWLSubClassOfAxiom;
import org.semanticweb.owlapi.reasoner.OWLReasoner;

/** Runs the configured CELOE and evaluates its OWLAPI expression under OWL entailment. */
public class RunCeloe {
    private static int expressionLength(OWLClassExpression expression) {
        if (!expression.isAnonymous()) {
            return 1;
        }
        if (expression instanceof OWLObjectIntersectionOf || expression instanceof OWLObjectUnionOf) {
            Set<OWLClassExpression> operands = ((OWLNaryBooleanClassExpression) expression).getOperands();
            return operands.size() - 1 + operands.stream().mapToInt(RunCeloe::expressionLength).sum();
        }
        throw new IllegalArgumentException("Unexpected hypothesis constructor: " + expression.getClassExpressionType());
    }

    private static void validateOntology(OWLOntology ontology) {
        if (!ontology.getImportsDeclarations().isEmpty()) {
            throw new IllegalArgumentException("The evaluator requires a self-contained ontology");
        }
        for (var axiom : ontology.getAxioms()) {
            if (axiom.isOfType(AxiomType.DECLARATION)) {
                continue;
            }
            if (axiom instanceof OWLSubClassOfAxiom subclass
                    && !subclass.getSubClass().isAnonymous() && !subclass.getSuperClass().isAnonymous()) {
                continue;
            }
            if (axiom instanceof OWLClassAssertionAxiom assertion
                    && !assertion.getClassExpression().isAnonymous() && !assertion.getIndividual().isAnonymous()) {
                continue;
            }
            throw new IllegalArgumentException("Unsupported ontology axiom: " + axiom);
        }
    }

    // Named subclass axioms and assertions have a least model. Positive Boolean
    // expressions are monotone, so its intersections and unions give exact entailment.
    private static Set<OWLNamedIndividual> instances(OWLReasoner reasoner, OWLClassExpression expression) {
        if (!expression.isAnonymous()) {
            return new HashSet<>(reasoner.getInstances(expression, false).getFlattened());
        }
        var operands = ((OWLNaryBooleanClassExpression) expression).getOperands().iterator();
        Set<OWLNamedIndividual> result = instances(reasoner, operands.next());
        while (operands.hasNext()) {
            Set<OWLNamedIndividual> next = instances(reasoner, operands.next());
            if (expression instanceof OWLObjectIntersectionOf) {
                result.retainAll(next);
            } else {
                result.addAll(next);
            }
        }
        return result;
    }

    private static void evaluate(Path path, String partition, OWLClassExpression expression, BufferedWriter out)
            throws Exception {
        OWLOntology ontology = OWLManager.createOWLOntologyManager().loadOntologyFromOntologyDocument(path.toFile());
        validateOntology(ontology);
        OWLReasoner reasoner = new ReasonerFactory().createReasoner(ontology);
        try {
            if (!reasoner.isConsistent()) {
                throw new IllegalStateException("Inconsistent ontology: " + path);
            }
            Set<String> positives = instances(reasoner, expression).stream()
                    .map(ind -> ind.getIRI().getShortForm()).collect(Collectors.toSet());
            Set<String> all = ontology.getIndividualsInSignature().stream()
                    .map(ind -> ind.getIRI().getShortForm()).collect(Collectors.toCollection(TreeSet::new));
            if (!all.containsAll(positives)) {
                throw new IllegalStateException("Unexpected inferred individual: " + path);
            }
            for (String id : all) {
                out.write(partition + "\t" + id + "\t" + (positives.contains(id) ? "p" : "e") + "\n");
            }
        } finally {
            reasoner.dispose();
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 4) {
            throw new IllegalArgumentException("Usage: RunCeloe CONFIG TRAIN_OWL TEST_OWL OUTPUT_DIR");
        }
        Path config = Path.of(args[0]);
        Path train = Path.of(args[1]);
        Path test = Path.of(args[2]);
        Path output = Path.of(args[3]);
        long start = System.nanoTime();
        CLI cli = new CLI(config.toFile());
        try {
            cli.init();
            double initialization = (System.nanoTime() - start) / 1e9;
            CELOE learner = (CELOE) cli.getLearningAlgorithm();
            start = System.nanoTime();
            learner.start();
            double learning = (System.nanoTime() - start) / 1e9;
            OWLClassExpression expression = learner.getCurrentlyBestDescription();
            if (expression == null) {
                throw new IllegalStateException("CELOE did not return an expression");
            }
            String rendered = new ManchesterOWLSyntaxOWLObjectRendererImpl().render(expression);
            String metadata = "expression\t" + rendered.replaceAll("\\s+", " ") + "\n"
                    + "expression_length\t" + expressionLength(expression) + "\n"
                    + "candidates_tested\t" + learner.getClassExpressionTests() + "\n"
                    + "initialization_seconds\t" + initialization + "\n"
                    + "learning_seconds\t" + learning + "\n";
            start = System.nanoTime();
            try (BufferedWriter out = Files.newBufferedWriter(output.resolve("inferred.tsv"), StandardCharsets.UTF_8)) {
                out.write("partition\tid\tprediction\n");
                evaluate(train, "train", expression, out);
                evaluate(test, "test", expression, out);
            }
            double evaluation = (System.nanoTime() - start) / 1e9;
            Files.writeString(output.resolve("learner.tsv"), metadata + "evaluation_seconds\t" + evaluation + "\n");
        } finally {
            if (cli.getContext() != null) {
                cli.close();
            }
        }
    }
}

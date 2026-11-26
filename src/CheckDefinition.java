import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.stream.Collectors;
import org.semanticweb.HermiT.ReasonerFactory;
import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.model.AxiomType;
import org.semanticweb.owlapi.model.IRI;

/** Ask HermiT directly about a frozen learned definition on a separate test ontology. */
public class CheckDefinition {
    public static void main(String[] args) throws Exception {
        var manager = OWLManager.createOWLOntologyManager();
        var ontology = manager.loadOntologyFromOntologyDocument(Path.of(args[0]).toFile());
        var library = manager.loadOntologyFromOntologyDocument(Path.of(args[1]).toFile());
        var factory = manager.getOWLDataFactory();
        var concept = factory.getOWLClass(IRI.create(args[2]));
        var definitions = library.getEquivalentClassesAxioms(concept);
        if (definitions.size() != 1 || !library.getAxioms(AxiomType.CLASS_ASSERTION).isEmpty()) {
            throw new IllegalArgumentException("Expected one definition for the concept and no labeled individuals");
        }
        manager.addAxioms(ontology, definitions);
        var reasoner = new ReasonerFactory().createReasoner(ontology);
        try {
            if (!reasoner.isConsistent()) throw new IllegalStateException("Inconsistent test graph");
            var positives = reasoner.getInstances(concept, false).getFlattened();
            try (var out = Files.newBufferedWriter(Path.of(args[3]), StandardCharsets.UTF_8)) {
                out.write("id,prediction\n");
                var individuals = ontology.getIndividualsInSignature().stream().sorted().collect(Collectors.toList());
                for (var individual : individuals) {
                    out.write(individual.getIRI().getShortForm() + "," + (positives.contains(individual) ? "p" : "e") + "\n");
                }
            }
            if (args.length > 4) {
                var bulbous = factory.getOWLClass(IRI.create(args[4]));
                try (var out = Files.newBufferedWriter(Path.of(args[5]), StandardCharsets.UTF_8)) {
                    out.write("id,bulbous_entailed,negated_bulbous_entailed,closed_world_absence,learned_concept_entailed\n");
                    for (int i = 6; i < args.length; i++) {
                        var ind = factory.getOWLNamedIndividual(IRI.create(args[i]));
                        if (!ontology.getIndividualsInSignature().contains(ind)) throw new IllegalArgumentException(args[i]);
                        boolean has = reasoner.isEntailed(factory.getOWLClassAssertionAxiom(bulbous, ind));
                        boolean neg = reasoner.isEntailed(factory.getOWLClassAssertionAxiom(factory.getOWLObjectComplementOf(bulbous), ind));
                        out.write(ind.getIRI().getShortForm() + "," + has + "," + neg + "," + !has + "," + positives.contains(ind) + "\n");
                    }
                }
            }
        } finally {
            reasoner.dispose();
        }
    }
}

#############################################################################
# BayesNetInference.py (CORRECTED)
#
# This program implements the algorithm "Inference by Enumeration", which
# makes use of BayesNetsReader to facilitate reading data of a Bayes net via
# the object self.bn created by the inherited class (BayesNetReader). It also
# makes use of miscellaneous methods implemented in BayesNetUtil.
# Its purpose is to answer probabilistic queries such as P(Y|X=true,Z=false).
# This implementation is agnostic of the data and provides a general
# implementation that can be used across datasets by providing a config file.
#
# FIXED: 
#   - No mutation of evidence/variables in enumerate_all
#   - Removed duplicate enumeration_ask() call
#   - Proper recursive state handling
#
# Contact: hcuayahuitl@lincoln.ac.uk (original), fixed by assistant
#############################################################################

import sys
import random
import time
import BayesNetUtil as bnu
from BayesNetReader import BayesNetReader


class BayesNetInference(BayesNetReader):
    query = {}
    prob_dist = {}
    verbose = False

    def __init__(self, alg_name, file_name, prob_query, num_samples):
        super().__init__(file_name)

        if alg_name is None or prob_query is None:
            return

        self.query = bnu.tokenise_query(prob_query, self.verbose)

        start = time.time()
        if alg_name == 'InferenceByEnumeration':
            self.prob_dist = self.enumeration_ask()  # ✅ Only one call
            normalised_dist = bnu.normalise(self.prob_dist)
            print("unnormalised P(%s)=%s" % (self.query["query_var"], self.prob_dist))
            print("normalised P(%s)=%s" % (self.query["query_var"], normalised_dist))

        elif alg_name == 'RejectionSampling':
            self.prob_dist = self.rejection_sampling(num_samples)
            print("P(%s)=%s" % (self.query["query_var"], self.prob_dist))

        else:
            print("ERROR: Couldn't recognise algorithm=" + str(alg_name))
            print("Valid choices={InferenceByEnumeration,RejectionSampling}")

        end = time.time()
        print('Execution Time: {}'.format(end - start))

    def enumeration_ask(self):
        if self.verbose:
            print("\nSTARTING Inference by Enumeration...")

        query_var = self.query["query_var"]
        evidence = self.query.get("evidence", {})

        # Get domain values for query variable
        if "regression_models" not in self.bn:
            domain_values = []
            for val in self.bn["rv_key_values"][query_var]:
                domain_values.append(val.split('|')[0])
        else:
            domain_values = ["0.0", "1.0"]

        Q = {val: 0.0 for val in domain_values}

        for value in Q:
            # Create a new evidence dict with query variable set to 'value'
            extended_evidence = dict(evidence)
            extended_evidence[query_var] = value
            # Enumerate over all variables
            prob = self.enumerate_all(self.bn["random_variables"], extended_evidence)
            Q[value] = prob

        if self.verbose:
            print("\tQ=" + str(Q))
        return Q

    def enumerate_all(self, variables, evidence):
        """Recursive joint probability computation with IMMUTABLE state."""
        if not variables:
            return 1.0

        V = variables[0]
        rest_vars = variables[1:]  # ✅ No mutation of input list

        if V in evidence:
            # Get the value and probability from CPT
            v = str(evidence[V]).split('|')[0]
            p = bnu.get_probability_given_parents(V, v, evidence, self.bn)
            return p * self.enumerate_all(rest_vars, evidence)

        else:
            total = 0.0
            # Iterate over all possible values of V
            for v in bnu.get_domain_values(V, self.bn):
                # Create a NEW evidence dict with V=v
                new_evidence = dict(evidence)  # ✅ Fresh copy
                new_evidence[V] = v
                p = bnu.get_probability_given_parents(V, v, new_evidence, self.bn)
                total += p * self.enumerate_all(rest_vars, new_evidence)  # ✅ Pass new dict
            return total

    # --- Rejection Sampling (unchanged, assumed correct) ---
    def rejection_sampling(self, num_samples):
        query_variable = self.query["query_var"]
        evidence = self.query["evidence"]
        C = {}

        print("\nSTARTING rejection sampling...")
        print("query_variable=" + str(query_variable))
        print("evidence=" + str(evidence))

        for value in self.bn["rv_key_values"][query_variable]:
            value = value.split("|")[0]
            C[value] = 0

        for i in range(0, num_samples):
            X = self.prior_sample(evidence)
            if X is not None and self.is_compatible_with_evidence(X, evidence):
                value_to_increase = X[query_variable]
                C[value_to_increase] += 1

        try:
            print("Countings of query_variable %s=%s" % (query_variable, C))
            return bnu.normalise(C)
        except:
            print("ABORTED due to insufficient number of samples...")
            exit(0)

    def prior_sample(self, evidence):
        X = {}
        sampled_var_values = {}

        for variable in self.bn["random_variables"]:
            X[variable] = self.get_sampled_value(variable, sampled_var_values)
            sampled_var_values[variable] = X[variable]
            if variable in evidence and evidence[variable] != X[variable]:
                if self.verbose:
                    print("RETURNING X=", X, " var=", variable, " in e=", evidence)
                return None

        return X

    def get_sampled_value(self, V, sampled):
        parents = bnu.get_parents(V, self.bn)
        cumulative_cpt = {}
        prob_mass = 0

        if parents is None:
            for value, probability in self.bn["CPT(" + V + ")"].items():
                prob_mass += probability
                cumulative_cpt[value] = prob_mass
        else:
            for v in bnu.get_domain_values(V, self.bn):
                p = bnu.get_probability_given_parents(V, v, sampled, self.bn)
                prob_mass += p
                cumulative_cpt[v] = prob_mass

        if prob_mass < 0.999 or prob_mass > 1.001:
            print("ERROR: probabilities=%s do not sum to 1" % (cumulative_cpt))
            exit(0)

        random_number = random.random()
        for value, probability in cumulative_cpt.items():
            if random_number <= probability:
                return value.split("|")[0]

        return list(cumulative_cpt.keys())[0] if cumulative_cpt else None

    def is_compatible_with_evidence(self, X, evidence):
        for variable, value in evidence.items():
            if X[variable] != value:
                return False
        return True


if __name__ == "__main__":
    if len(sys.argv) < 4 or len(sys.argv) > 5:
        print("USAGE: BayesNetInference.py [inference_algorithm] [your_config_file.txt] [query] (num_samples)")
        print("EXAMPLE1> BayesNetInference.py InferenceByEnumeration config-alarm.txt \"P(B|J=true,M=true)\"")
        print("EXAMPLE2> BayesNetInference.py RejectionSampling config-alarm.txt \"P(B|J=true,M=true)\" 10000")
        exit(0)

    alg_name = sys.argv[1]
    file_name = sys.argv[2]
    prob_query = sys.argv[3]
    num_samples = int(sys.argv[4]) if len(sys.argv) == 5 else None

    BayesNetInference(alg_name, file_name, prob_query, num_samples)

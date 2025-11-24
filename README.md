# AAI1
```
1
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from pybbn.graph.dag import Bbn
from pybbn.graph.dag import Edge, EdgeType
from pybbn.graph.jointree import EvidenceBuilder
from pybbn.graph.node import BbnNode
from pybbn.graph.variable import Variable
from pybbn.pptc.inferencecontroller import InferenceController

pd.options.display.max_columns = 50

df = pd.read_csv('weatherAUS.csv', encoding='utf-8')
df = df[pd.isnull(df['RainTomorrow']) == False]
df = df.fillna(df.mean(numeric_only=True))

df['WindGustSpeedCat'] = df['WindGustSpeed'].apply(lambda x: '0.<=40' if x <= 40 else '1.40-50' if 40 < x <= 50 else '2.>50')
df['Humidity9amCat'] = df['Humidity9am'].apply(lambda x: '1.>60' if x > 60 else '0.<=60')
df['Humidity3pmCat'] = df['Humidity3pm'].apply(lambda x: '1.>60' if x > 60 else '0.<=60')

print(df.head())

def probs(data, child, parent1=None, parent2=None):
    if parent1 is None:
        prob = pd.crosstab(data[child], 'Empty', margins=False, normalize='columns').sort_index().to_numpy().reshape(-1).tolist()
    else:
        if parent2 is None:
            prob = pd.crosstab(data[parent1], data[child], margins=False, normalize='index').sort_index().to_numpy().reshape(-1).tolist()
        else:
            prob = pd.crosstab([data[parent1], data[parent2]], data[child], margins=False, normalize='index').sort_index().to_numpy().reshape(-1).tolist()
    return prob

H9am = BbnNode(Variable(0, 'H9am', ['<=60', '>60']), probs(df, child='Humidity9amCat'))
H3pm = BbnNode(Variable(1, 'H3pm', ['<=60', '>60']), probs(df, child='Humidity3pmCat', parent1='Humidity9amCat'))
W = BbnNode(Variable(2, 'W', ['<=40', '40-50', '>50']), probs(df, child='WindGustSpeedCat'))
RT = BbnNode(Variable(3, 'RT', ['No', 'Yes']), probs(df, child='RainTomorrow', parent1='Humidity3pmCat', parent2='WindGustSpeedCat'))

bbn = Bbn() \
    .add_node(H9am) \
    .add_node(H3pm) \
    .add_node(W) \
    .add_node(RT) \
    .add_edge(Edge(H9am, H3pm, EdgeType.DIRECTED)) \
    .add_edge(Edge(H3pm, RT, EdgeType.DIRECTED)) \
    .add_edge(Edge(W, RT, EdgeType.DIRECTED))

join_tree = InferenceController.apply(bbn)

pos = {0: (-1, 2), 1: (-1, 0.5), 2: (1, 0.5), 3: (0, -1)}

options = {
    "font_size": 16,
    "node_size": 4000,
    "node_color": "pink",
    "edgecolors": "blue",
    "edge_color": "green",
    "linewidths": 5,
    "width": 5,
}

n, d = bbn.to_nx_graph()
nx.draw(n, with_labels=True, labels=d, pos=pos, **options)

ax = plt.gca()
ax.margins(0.10)
plt.axis("off")
plt.show()

------------------------------------------------------------------------------
2
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

network = DiscreteBayesianNetwork([
    ('Burglary','Alarm'),
    ('Earthquake','Alarm'),
    ('Alarm','JohnCalls'),
    ('Alarm','MaryCalls')
])

cpd_burglary = TabularCPD(variable='Burglary', variable_card=2,
                          values=[[0.999], [0.001]])

cpd_earthquake = TabularCPD(variable='Earthquake', variable_card=2,
                            values=[[0.998], [0.002]])

cpd_alarm = TabularCPD(
    variable='Alarm', variable_card=2,
    values=[
        [0.999, 0.71, 0.06, 0.05],
        [0.001, 0.29, 0.94, 0.95]
    ],
    evidence=['Burglary','Earthquake'],
    evidence_card=[2,2]
)

cpd_john_calls = TabularCPD(
    variable='JohnCalls', variable_card=2,
    values=[[0.95,0.1], [0.05,0.9]],
    evidence=['Alarm'], evidence_card=[2]
)

cpd_mary_calls = TabularCPD(
    variable='MaryCalls', variable_card=2,
    values=[[0.99,0.3], [0.01,0.7]],
    evidence=['Alarm'], evidence_card=[2]
)

network.add_cpds(cpd_burglary, cpd_earthquake, cpd_alarm, cpd_john_calls, cpd_mary_calls)

assert network.check_model()

inference = VariableElimination(network)

evidence = {'JohnCalls': 1, 'MaryCalls': 0}
result = inference.query(variables=['Burglary'], evidence=evidence)
print("P(Burglary | JohnCalls=1, MaryCalls=0):")
print(result)

evidence1 = {'JohnCalls': 1, 'MaryCalls': 1}
result2 = inference.query(variables=['Burglary'], evidence=evidence1)
print("\nP(Burglary | JohnCalls=1, MaryCalls=1):")
print(result2)

-----------------------------------------------------------------------------------------------
3
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.sampling import GibbsSampling
import networkx as nx
import matplotlib.pyplot as plt

alarm_model = DiscreteBayesianNetwork(
    [
        ("Burglary", "Alarm"),
        ("Earthquake", "Alarm"),
        ("Alarm", "JohnCalls"),
        ("Alarm", "MaryCalls"),
    ]
)

cpd_burglary = TabularCPD(
    variable="Burglary", variable_card=2, values=[[0.999], [0.001]]
)
cpd_earthquake = TabularCPD(
    variable="Earthquake", variable_card=2, values=[[0.998], [0.002]]
)
cpd_alarm = TabularCPD(
    variable="Alarm",
    variable_card=2,
    values=[[0.999, 0.71, 0.06, 0.05], [0.001, 0.29, 0.94, 0.95]],
    evidence=["Burglary", "Earthquake"],
    evidence_card=[2, 2],
)
cpd_johncalls = TabularCPD(
    variable="JohnCalls",
    variable_card=2,
    values=[[0.95, 0.1], [0.05, 0.9]],
    evidence=["Alarm"],
    evidence_card=[2],
)
cpd_marycalls = TabularCPD(
    variable="MaryCalls",
    variable_card=2,
    values=[[0.1, 0.7], [0.9, 0.3]],
    evidence=["Alarm"],
    evidence_card=[2],
)

alarm_model.add_cpds(
    cpd_burglary, cpd_earthquake, cpd_alarm, cpd_johncalls, cpd_marycalls
)

print("Bayesian Network Structure")
print(alarm_model)

G = nx.DiGraph()
nodes = ['Burglary', 'Earthquake', 'JohnCalls', 'MaryCalls']
edges = [('Burglary','Alarm'), ('Earthquake','Alarm'),
         ('Alarm','JohnCalls'), ('Alarm','MaryCalls')]
G.add_nodes_from(nodes)
G.add_edges_from(edges)

pos = {
    'Burglary': (0, 0),
    'Earthquake': (2, 0),
    'Alarm': (1, -2),
    'JohnCalls': (0, -4),
    'MaryCalls': (2, -4)
}

nx.draw(G, pos, with_labels=True, node_size=1500,
        node_color="skyblue", font_size=10,
        font_weight="bold", arrowsize=20)

plt.title("Bayesian Network: Burglar Alarm Problem")
plt.show()

gibbssampler = GibbsSampling(alarm_model)
num_samples = 10000
samples = gibbssampler.sample(size=num_samples)

query_variable = "Burglary"
query_result = samples[query_variable].value_counts(normalize=True)

print("\n Approximate probabilities of {}:".format(query_variable))
print(query_result)


------------------------------------------------------------------------------------------------------
4
import numpy as np

trasition_matrix = np.array([[0.7, 0.3], [0.4, 0.6]])
emission_matrix = np.array([[0.1, 0.9], [0.8, 0.2]])
initial_probablities = np.array([0.5, 0.5])
observed_sequence = np.array([1, 1, 1, 0, 0, 1])

alpha = np.zeros((len(observed_sequence), len(initial_probablities)))
alpha[0, :] = initial_probablities * emission_matrix[:, observed_sequence[0]]

for t in range(1, len(observed_sequence)):
    for j in range(len(initial_probablities)):
        alpha[t, j] = emission_matrix[j, observed_sequence[t]] * np.sum(alpha[t-1, :] * trasition_matrix[:, j])

probability = np.sum(alpha[-1, :])
print("The probability of observed sequence is:", probability)

most_likely_sequence = []
for t in range(len(observed_sequence)):
    if alpha[t, 0] > alpha[t, 1]:
        most_likely_sequence.append("sunny")
    else:
        most_likely_sequence.append("rainy")

print("The most likely sequence of weather is:", most_likely_sequence)

----------------------------------------------------------------------------------------------------------
5
import numpy as np

class KalmanFilter:
    def __init__(self, F, H, Q, R, x0, P0):
        self.F = F 
        self.H = H 
        self.Q = Q 
        self.R = R 
        self.x = x0 
        self.P = P0 
    def predict(self):
      self.x = np.dot(self.F, self.x)
      self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

    def update (self, z):
      y=z - np.dot(self.H, self.x)
      S = np.dot (np.dot(self.H, self.P), self.H.T)+ self.R
      K = np.dot (np.dot (self.P, self.H.T), np.linalg.inv(S))
      self.x = self.x + np.dot (K, y)
      self.P = np.dot (np.eye(self.F.shape[0]) -np.dot (K, self.H), self.P)
dt = 0.1
F = np.array([[1, dt], [0, 1]])
H = np.array([[1, 0]])
Q = np.diag([0.1, 0.1])
R = np.array([[1]])
x0 = np.array([0, 0])
P0 = np.diag([1, 1])
kf=KalmanFilter(F,H,Q,R,x0,P0)

true_states = []
measurements = []
for i in range(100):
  true_states.append([i*dt, 1]) 
  measurements.append(i*dt +np.random.normal(scale=1))
est_states=[]
for z in measurements:
  kf.predict()
  kf.update (np.array([z]))
  est_states.append(kf.x)

import matplotlib.pyplot as plt
plt.plot([s[0] for s in true_states], label='true')
plt.plot([s[0] for s in est_states], label='estimate')
plt.legend()
plt.show()

-------------------------------------------------------------------------------------------------
6
import nltk
#import wordnet
nltk.download( 'punkt' )
nltk.download('wordnet')
from nltk.tokenize import word_tokenize
nltk.download( 'averaged_perceptron_tagger' )
sentence=input ()

words = word_tokenize(sentence)

pos_tags= nltk.pos_tag(words)
from nltk.corpus import wordnet

synonyms =[]
antonyms =[]
for word in words:
	for syn in wordnet.synsets(word) :
		for lemma in syn.lemmas():
			synonyms . append (lemma . name( ) )
			if lemma . antonyms():
				antonyms . append ( lemma. antonyms ( ) [0] . name ( ) )

print ( "Synonyms : " ,set (synonyms) )
print ( "Antonyms : " ,set(antonyms) )

-----------------------------------------------------------------------------------------
7
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer

nltk.download('punkt')
nltk.download('stopwords')

def preprocess_text(text):
    words = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_words = [word for word in words if word.lower() not in stop_words and word.isalnum()]
    stemmer = PorterStemmer()
    stemmed_words = [stemmer.stem(word) for word in filtered_words]
    return stemmed_words

def generate_summary(text, num_sentences=3):
    sentences = sent_tokenize(text)
    preprocessed_text = preprocess_text(text)
    word_frequencies = nltk.FreqDist(preprocessed_text)
    sentence_scores = {}
    
    for sentence in sentences:
        for word, freq in word_frequencies.items():
            if word in sentence.lower():
                if sentence not in sentence_scores:
                    sentence_scores[sentence] = freq
                else:
                    sentence_scores[sentence] += freq

    summary_sentences = sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:num_sentences]
    return ' '.join(summary_sentences)

if __name__ == "__main__":
    input_text = """
    Natural language processing (NLP) is a subfield of artificial intelligence.
    It involves the development of algorithms and models that enact NLP.
    NLP is used in various applications, including chatbots, language Understanding, and language generation.
    This program demonstrates a simple text summarization using NLP"""
    
    summary = generate_summary(input_text)
    print("Origina1 Text:")
    print(input_text)
    print("\nSummary:")
    print(summary)



--------------------------------------------------------------------------------------------------
8
import speech_recognition as sr
def record_audio():
    r=sr.Recognizer()
    r.energy_threshold = 6000
    voicedata=''
    try:
        with sr.Microphone() as source:
            audio=r.listen(source)
            voicedata=r.recognize_google(audio)            
    except sr.UnknownValueError:
        print("Unable to Recognize Audio")
    except sr.RequestError:
        print("Unable to find the Resource")
    return voicedata
while True:
    print("Say Something ....")
    text=record_audio()
    print(text)
    if text=="stop" or text=="close" or text=="exit":
        exit(1)

```

#lecture 3
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
#runnable parallel ek type ka runnable hota h jiski help se aap parallely mutiple chains ko execute kr skte ho 

load_dotenv()

model1=ChatOpenAI(model='gpt-4') #1st model

model2=ChatAnthropic(model_name='claude-3-7-sonnet-20250219')#2nd model you can use free wale models also

#1st prompt jaha hum 1st model ko bolenge ek text mai apko de ra hoon ap palat kr usk mujhe notes generate krke do
prompt1 = PromptTemplate(
    template='Generate short and simple notes from the following text \n {text}',
    input_variables=['text']
)
#2nd prompt jaha hum 2nd model ko bolenge ek text mai apko de ra hoon ap palat kr mujhe quiz generate krke do
prompt2 = PromptTemplate(
    template='Generate 5 short question answers from the following text \n {text}',
    input_variables=['text']
)

#final prompt jaha pr hume dono outputs ko maerge krna h 
prompt3 = PromptTemplate(
    template='Merge the provided notes and quiz into a single documents \n notes -> {notes} and quiz -> {quiz}',
    input_variables=['notes','quiz']
)

parser=StrOutputParser

#chains ko hum do parts me develop krenge 
#1st part me parallel chains ko develop kreneg jism model1,model2,notes and quiz hai
#2nd part me hum maerging wale part ko develop krenge

#1st chain (PARALLEL CHAINS DEVELOP KRNA H=for this we need runnableparallel import it upar
parallel_chain=RunnableParallel({ #ab runnableparallel me ap ek sath kitni bhi parallel chains ko execte kra skte ho 
#ab issi ne ek dictionary provide krni h jism dono chains ko ek naam dena h like 1st chain=notes 2nd chain=quiz 
    'notes': prompt1 | model1 | parser,
    'quiz' : prompt2 | model2 | parser
})

#2nd chain (MERGING CHAIN)
merge_chain=prompt3 | model1 | parser

#final chain (parallel chain + merge chain)
chain = parallel_chain | merge_chain

text = """
Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:

Effective in high dimensional spaces.

Still effective in cases where number of dimensions is greater than the number of samples.

Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.

Versatile: different Kernel functions can be specified for the decision function. Common kernels are provided, but it is also possible to specify custom kernels.

The disadvantages of support vector machines include:

If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.
SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation (see Scores and probabilities, below).

The support vector machines in scikit-learn support both dense (numpy.ndarray and convertible to that by numpy.asarray) and sparse (any scipy.sparse) sample vectors as input. However, to use an SVM to make predictions for sparse data, it must have been fit on such data. For optimal performance, use C-ordered numpy.ndarray (dense) or scipy.sparse.csr_matrix (sparse) with dtype=float64.
"""

result=chain.invoke({'text':text})

print(result)

#lecture 13 in copy
#lecture 4 in conditional_chain.py
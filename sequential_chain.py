#lecture 2
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

#prompt1 using prompttemplate
prompt1=PromptTemplate(
    template='Genrate a detailed report on {topic}',
    input_variables=['topic']
)
#prompt 2
prompt2=PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)
#a model
model=ChatOpenAI(model='gpt-4')
#a parser
parser=StrOutputParser()

chain=prompt1 | model | parser | prompt2 | model | parser

result=chain.invoke({'topic':'Unemployment in India'})

print(result)

#lecture 12 in copy
#lecture 3 in parallel_chain.py
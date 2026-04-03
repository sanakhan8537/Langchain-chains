#lecture 4
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableBranch,RunnableLambda
 #RB ki help se if else laga kr chains ko execute kr skte #4.1 #4.12 is runnablelambda
from langchain_core.output_parsers import PydanticOutputParser#4.0
from pydantic import BaseModel,Field#4.0
from typing import Literal#4.0

load_dotenv()

#a model
model=ChatOpenAI(model='gpt-4')
#a parser
parser=StrOutputParser()

#making a class feedback jo ki basemodel se inhiert kr rhi iss class k andar ek he attribute h sentiment jo
#ki ek literal h jiski value ya to positive ya negative hogi
class Feedback(BaseModel):#4.0
    sentiment:Literal['positive','negative']=Field(description='Give the sentiment of the feedback')

#making a 2nd parser jo ki pydantic output parser hoga aur pydantic object me feedback ko bhej denge
parser2 = PydanticOutputParser(pydantic_object=Feedback)#4.0

prompt1 = PromptTemplate(
    template='Classify the sentiment of the following feedback text into postive or negative \n {feedback} \n {format_instruction}',#4.0 of {format_instruction}
    input_variables=['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}#4.0
)

#chain 1 (feedback to model wala part)
classifier_chain = prompt1 | model | parser2 #parser2 bheje h becoz hme pydantic wala parser chahiye

# result=classifier_chain.invoke({'feedback':'This is a wonderful smartphone'}).sentiment
# #isse ya to positive ya to negative he  aaega the output will be consistent isk alawa kuch ni aaaega 
# #for classifier_Chain sahi se work all the 4.0 steps were added 
# print(result)
#ye isiliye kiya taki check kr ske classifier wala chain sahi se kam kr ra na 

prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)#4.11

prompt3 = PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)#4.11

#chain 2 (posiitve negavtive wala part)
branch_chain = RunnableBranch( #4.1 branch chain banega runnable branch ki help se 
#ab runnable branch me aap muliple tuples bhejte ho () like this har tuple we u pss 2 things 
#1st-condition 2nd=condition true hone pe konsa chain execute krna chahte ho
#for this we need to make two prompts 4.11  
(lambda x:x.sentiment == 'positive', prompt2 | model | parser),#hum yaha pr ek function chala rhe 
#uss function ko ek input mil ra x wo x jo output me aaega positive or negative hai 
#to agar x positive h to ye execute kro jo ki prompt2|model|parser hai 
    (lambda x:x.sentiment == 'negative', prompt3 | model | parser),#agar negative h to prompt3|model|parser
    RunnableLambda(lambda x: "could not find sentiment")#4.12 upar 
)
#in simple hamare pss ek x h jisme sentiment ya to positive h ya negative h ab mai pehle usse sawal puch ra
#ky positive h to prompt2 | model | parser ye chain execute ho ra same for negative ka condition

#final chain
chain = classifier_chain | branch_chain

print(chain.invoke({'feedback': 'This is a beautiful phone'}))
#comes Thank you so much for your positive feedback. We're pleased to hear that you've had a satisfactory experience. We look forward to serving you again in the future!
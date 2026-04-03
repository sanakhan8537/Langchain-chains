#lecture 1
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

#prompt
prompt=PromptTemplate( #we are making prompt w.r.help of prompt template
    template='Generate 5 interesting facts about {topic}',
    input_variables=['topic']
)

#model
model=ChatOpenAI(model='gpt-4')

#parser
parser=StrOutputParser() #parser jo hme output string format m nikal kr de 

#forming chain of all the above three prompt,model and parser
chain = prompt | model | parser

result=chain.invoke({'topic':'cricket'}) #invoke means trigger krna h jisme first step pe jo input hai wo yaha rkhna h to 1st ki prompt 
#to iska input invoke sath denge which is topic
#ab topic cricket input jakr prompt ko milega prompt k andar jo invoke function h wo automatically call hoga
#usse hme prompt mil jaega wwhich is generate 5 interesting....fir ye promopt hum bhej denge model pss 
#model ka invoke function automatically call ho jaega waha se hme palat kr response milega jisme khub sara
#metadata hoga wo sabkuch utha kr hum parser pss bhej denge aur parser ka invoke function call hoga ya parse 
#method call hoga aur palat kr hme sirf string milega 
print(result)

chain.get_graph().print_ascii() #iss line se aap apna chain visualize kr paoge means chain kaise work kr ra
#wo dikhega also install this to run this=pip install grandalf

#lecture 11 in copy
#lecture 2 in 
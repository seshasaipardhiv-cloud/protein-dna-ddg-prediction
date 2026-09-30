#!/opt/websites/anaconda/envs/hari_37/bin/python
'''#!/usr/bin/env python3.7'''
import cgi, os
from functools import total_ordering
import sys
import networkx as nx
import os
import biographs as bg
import time
import shutil
import subprocess
import math
import numpy as np
from os import path
import ssl
#ssl._create_default_https_context = ssl._create_unverified_context
import uuid
import cgitb;
cgitb.enable()
import timeit
start = timeit.default_timer()
import shutil
#import wget
import glob
import Bio.PDB as bpdb
from Bio.PDB import is_aa
from Bio.PDB import PDBParser, PDBIO, Select
import urllib
import os
import numpy as np
import re
import pandas as pd
import math
from Bio import PDB
import warnings
from Bio.PDB.PDBExceptions import PDBConstructionException, PDBConstructionWarning
'''
form = cgi.FieldStorage()
pdb_id=form.getvalue('fname')
mutant=form.getvalue('input_mutations')
if form['pdbf'].filename:          
	fileitem=form['pdbf'].filename
else:
	fileitem=b""
if form['mutf'].filename:          
	mutfile=form['mutf'].filename
else:
	mutfile=b""
pdb_id=pdb_id.lower()
'''
do=input("Enter the type of input: 'pdb-id' or 'pdb-file'")
if do=="pdb-id":
	inn=input("Enter the PDB-ID")
	pdb_id=inn
	#chain=""
	#dchain=""
	pdb_file=b""
	pdb_id=pdb_id.lower()
if do=='pdb-file':
	inn=input("Enter the PDB file name in current folder")
	pdb_file=inn
	pdb_id=""
	#chain=""
	#dchain=""
mutant=input("Please the mutations in the following format 'chain:wt-position-mutation'.(For eg. A:F51A For mutations has to be made in multiple chains of homomer, use as A-B:H49D)")
mutfile=b""
#strand=input("Please select if the DNA is single/double stranded, eg: 'Double/Single'")
pdb_id=pdb_id.lower()
#import sys
sys.stdout.flush()
print ('Content-Type: text/html\r\n')
print('/r/n')
#os.system("rm -r pd_res_*")
if __name__ == '__main__':
	print('<div style="height:400px">')
	print('</div>')
	print('<div style="vertical-align: middle;">')
	print("<center><div style='width:1000px;height:200px;border:solid black; font-size:20px;size = '+4''>")
	print("Feature calculations...")
	print("<br>")
	print("<center><div style='width:1000px;height:100px;border-top:solid black;font-size:15px;size = '+2''>")
	print('Please wait until the calculations are done')
	print('<br>')
	if pdb_id!="" and mutant!=""and pdb_file==b"" and mutfile==b"":
		pdb_id_up=pdb_id.upper()
		method=1
	elif pdb_id==""and pdb_file=="":
		print ('Content-Type: text/html\r\n')
		print('/r/n')
		print ('<html><head><title>Input error</title><body>PDB ID is missing</body></html>')
		exit()
	elif mutant=="" and mutfile=="":
		print ('Content-Type: text/html\r\n')
		print('/r/n')
		print ('<html><head><title>Input error</title><body>Provide the mutation</body></html>')
		exit()
	elif pdb_id=="" and pdb_file!=b"":
		fileitem=pdb_file
		method=2
		if fileitem.filename:
			fn = os.path.basename(fileitem.filename)
			open('tmp/' + fn, 'wb').write(fileitem.file.read())
	elif mutant=="" and mutfile!="":
		fileitem=mutfile
		method=3
		if fileitem.filename:
			fn = os.path.basename(fileitem.filename)
			open('tmp/' + fn, 'wb').write(fileitem.file.read())	
	else:
		print ('<html><head><title>Input error</title><body>No input found</body></html>')
		exit()
	
	pdb_id_up=pdb_id
	if method==1:
		dir_path = os.path.dirname(os.path.realpath(__file__))
		randname="pd_res_"+uuid.uuid4().hex
		path = os.path.join(dir_path, randname)
		os.mkdir(path,0o777)
		os.system("chmod -R 777 {}".format(path))
		#os.system("chmod 777 bin")
		os.system("chmod +x bin")
		os.chdir(path)
		#print(os.listdir())
		#print(path)
		#shutil.copyfile("../1aay.pdb", "1aay.pdb")
		os.system("wget 'https://files.rcsb.org/download/{}.pdb1'".format(pdb_id_up))
		os.system("mv  "+pdb_id_up+".pdb1 "+pdb_id_up+".pdb")
		mut_list=mutant.split()
		print(mut_list)
	elif method==2:
		dir_path = os.path.dirname(os.path.realpath(__file__))
		randname=uuid.uuid4().hex
		path = os.path.join(dir_path, randname)
		os.mkdir(path,0o777)
		os.system("chmod -R 777 {}".format(path))
		os.chdir(path)
		os.system("mv ../tmp/{} input.pdb".format(fn))
		pdb_id_up='input'
	elif method==3:
		dir_path = os.path.dirname(os.path.realpath(__file__))
		randname=uuid.uuid4().hex
		path = os.path.join(dir_path, randname)
		os.mkdir(path,0o777)
		os.system("chmod -R 777 {}".format(path))
		os.chdir(path)
		os.system("mv ../tmp/{} mutant.txt".format(fn))
		pdb_id_up='input'
		with open(r"mutant.txt") as file:
			mut_list=file.read().splitlines() 
		print(mut_list)
	
	print("</div></center></div>")
	print("<html>")
	print("<div style='width:100px;height:1px;overflow:hidden;'>")
	
	#shutil.copyfile("../clean_pdb.py", "clean_pdb.py")
	#os.system(r"python3 clean_pdb.py {}.pdb".format(pdb_id_up))
	#redirectURL = "%s/result.py" % randname
	#print ('Content-Type: text/html\r\n')
	#print ('<html>')
	#print ('  <head>')
	#print ('	<meta http-equiv="refresh" content="0;url=%s" />' % redirectURL)
	#print('	<title>You are going to be redirected</title>')
	class ProtSelect(Select):
		warnings.simplefilter('ignore', PDBConstructionWarning)
		warnings.simplefilter('ignore', FutureWarning)
		def accept_residue(self, residue):
			if not is_aa(residue, standard=True):
				res = residue.id[0]
				if not res == "W":
					return True
			else:
				return False
	class ProtSelect1(Select):
		def accept_residue(self, residue):
			warnings.simplefilter('ignore', PDBConstructionWarning)
			warnings.simplefilter('ignore', FutureWarning)
			if is_aa(residue, standard=True):
				return True
			else:
				return False
	
	parser = PDBParser()
	try:
		structure = parser.get_structure(pdb_id_up, pdb_id_up+".pdb")
	except:
		print("<center><div style='width:1000px;height:1000px;border-top:solid black;font-size:30px;color:red;size = '+2''>")
		print("Check if the PDB ID is correct")
		print("</div>")
		exit()
	
	modell = structure[0]
	io = bpdb.PDBIO()
	io.set_structure(modell)
	modd=0
	io.save('dna_'+pdb_id_up+'.pdb', ProtSelect())
	io.save('apo_'+pdb_id_up+'.pdb', ProtSelect1())
	with open('dna_'+pdb_id_up+'.pdb') as filedna:
		with open('apo_'+pdb_id_up+'.pdb') as protfile:
			if len(filedna.readlines())<3 or len(protfile.readlines())<3:
				for modd in range(1,len(structure)):
					modell = structure[modd]
					io = bpdb.PDBIO()
					io.set_structure(modell)
					io.save('dna_'+pdb_id_up+'.pdb', ProtSelect())
					io.save('apo_'+pdb_id_up+'.pdb', ProtSelect1())
					if not len(filedna.readlines())<5 or not len(protfile.readlines())<5:
						break
	
	shutil.copyfile("../foldx", "foldx")
	shutil.copyfile("../rotabase.txt", "rotabase.txt")
	shutil.copyfile("../naccess", "naccess")
	#shutil.copyfile("../bin","bin")
	shutil.copyfile("../style4.css", "style4.css")
	#shutil.copyfile("../clean_pdb.py", "clean_pdb.py")
	#os.system(r"python3 clean_pdb.py {}.pdb".format(pdb_id_up))
	shutil.copyfile("../index.txt", "index.txt")
	shutil.copyfile("../footer.txt", "footer.txt")
	shutil.copyfile("../dssp","dssp")
	shutil.copyfile("../hbplus","hbplus")
	shutil.copyfile("../x3dna-dssr","x3dna-dssr")
	shutil.copyfile("../dna_4vdrch.csv", "dna_4vdrch.csv")
	shutil.copyfile("../aa_20vdrch.csv", "aa_20vdrch.csv")
	#shutil.copyfile("../potential_res.csv","potential_res.csv")
	os.system("chmod -R +x {}".format("foldx"))
	os.system("chmod -R +x {}".format("naccess"))
	os.system("chmod -R 777 {}".format("naccess"))
	os.system("chmod -R +x {}".format("bin"))
	os.system("chmod -R +x {}".format("dssp"))
	os.system("chmod -R 777 {}".format(path))
	d={"A":"ALA", "R":"ARG", "N":"ASN", "D":"ASP",
              "C":"CYS", "E":"GLU", "Q":"GLN", "G":"GLY",
              "H":"HIS", "I":"ILE", "L":"LEU", "K":"LYS",
              "M":"MET", "F":"PHE", "P":"PRO", "S":"SER",
              "T":"THR", "W":"TRP", "Y":"TYR", "V":"VAL"}
	d1 = {'CYS': 'C', 'ASP': 'D', 'SER': 'S', 'GLN': 'Q', 'LYS': 'K',
     'ILE': 'I', 'PRO': 'P', 'THR': 'T', 'PHE': 'F', 'ASN': 'N', 
     'GLY': 'G', 'HIS': 'H', 'LEU': 'L', 'ARG': 'R', 'TRP': 'W', 
     'ALA': 'A', 'VAL':'V', 'GLU': 'E', 'TYR': 'Y', 'MET': 'M'}        
	print ('Content-Type: text/html\r\n')
	print('/r/n')
	p2=subprocess.Popen("./x3dna-dssr --pair-only -i="+pdb_id_up+".pdb >strand.out",shell=True)
	p2.wait()
	with open(r"strand.out") as file:
                #y=["Double" for o in file.readlines() if "total number of base pairs" in o]
                if len(file.readlines())>1:
                        strand="Double"
                else:
                        strand="Single"
	with open("result.txt","w") as resultout:
		for mut_ind in mut_list:
			print(strand)#print("</div>")
			#print("<center><div style='width:1000px;height:50px;font-size:18px;color:black;size = '+2''>")
			#print("Calculating the features for:"+mut_ind)
			#print("</div>")
			#print("<div style='width:100px;height:1px;overflow:hidden;'>")
			mut=mut_ind.split(":")
			mut=mut[1][0]+":"+mut[0]+":"+mut[1][1:-1]+":"+mut[1][-1]
			mut=mut.split(":")
			#print(mut)
			mut1=mut[0]+mut[2]+mut[3]
			chain=mut[1].split("-")
			#print(mut1,chain)
			parser = PDBParser()
			structure = parser.get_structure(pdb_id_up, pdb_id_up+".pdb")
			for chains in structure[modd]:
				if chains in chain:
					if len(chains)>=int(mut[2]):
						#print(list(chains))
						residue = chains[int(mut[2])]
						#print(residue.get_resname())
						print(chains[(int(mut[2]))])
						print(residue.get_resname())
						if d1[residue.get_resname()]!=mut[0]:
							print("</div>")
							print("<center><div style='width:1000px;height:1000px;border-top:solid black;font-size:30px;color:red;size = '+2''>")
							print("Wild-type position does not match")
							print("</div>")
							print("<div style='width:100px;height:1px;overflow:hidden;'>")
							exit()
			with open("pymoll_sample.py",'w') as file:
				file.write("import pymol\n")
				file.write("from pymol import cmd\n")
				file.write('cmd.wizard("mutagenesis")\n')
				file.write("cmd.load('"+pdb_id_up+".pdb')\n")
				file.write('cmd.get_wizard().set_mode("'+d[mut[3]]+'")\n')
				print(chain)
				file.write('for cha in '+str(chain)+':\n')
				file.write('	cha=cha.strip()\n')
				file.write('	cmd.get_wizard().do_select("chain "+cha+" and resid '+mut[2]+'")\n')
				file.write('	cmd.frame(1)\n')
				file.write('	cmd.get_wizard().apply()\n')
				file.write('cmd.save("'+path+'/'+pdb_id_up+"_"+mut1+'.pdb")\n')
			#os.chdir("/var/www/html/bioinfo2/cgi-bin/pdamutpred/Harini_Pymol/")
			print(path)
			print ('Content-Type: text/html\r\n')
			print('/r/n')
			#p2=subprocess.Popen("./foldx --command=AnalyseComplex --pdb-dir=../"+randname+" --pdb="+pdb_id_up+".pdb --complexWithDNA=True",  shell=True)
			p1=subprocess.Popen("/var/www/html/bioinfo2/cgi-bin/pdamutpred/Harini_Pymol/PyMOL-3.0.0_appveyor664-Linux-x86_64-py310/pymol/pymol -cq pymoll_sample.py",stdout=subprocess.PIPE, shell=True)
			p1.wait()
			print(os.listdir())
			
			print(os.listdir())
			if strand=="Single":
				class ProtSelect(Select):
					warnings.simplefilter('ignore', PDBConstructionWarning)
					warnings.simplefilter('ignore', FutureWarning)
					def accept_residue(self, residue):
						if not is_aa(residue, standard=True):
							res = residue.id[0]
							if not res == "W":
								return True
						else:
							return False
				class ProtSelect1(Select):
					def accept_residue(self, residue):
						warnings.simplefilter('ignore', PDBConstructionWarning)
						warnings.simplefilter('ignore', FutureWarning)
						if is_aa(residue, standard=True):
							return True
						else:
							return False
				os.system("chmod -R 777 "+pdb_id_up+"_"+mut1+".pdb")
				parser = PDBParser()
				#try:
				structure = parser.get_structure(pdb_id_up+"_"+mut1, pdb_id_up+"_"+mut1+".pdb")
				#except:
				#	print("<center><div style='width:1000px;height:1000px;border-top:solid black;font-size:30px;color:red;size = '+2''>")
				#	print("Check if the PDB ID is correct")
				#	print("</div>")
				#	exit()
				
				modell = structure[modd]
				io = bpdb.PDBIO()
				io.set_structure(modell)
				#modd=0
				io.save('dna_'+pdb_id_up+"_"+mut1+".pdb", ProtSelect())
				io.save('apo_'+pdb_id_up+"_"+mut1+".pdb", ProtSelect1())
				#p1=subprocess.Popen("/var/www/html/bioinfo2/cgi-bin/pdamutpred/Harini_Pymol/PyMOL-3.0.0_appveyor664-Linux-x86_64-py310/pymol/pymol -cq pymoll_sample.py", shell=True)
				import sys
				sys.stdout.flush()
				print(os.getcwd())
				print(pdb_id_up)
	#***********************************************************************************************************************************************************************************************
				os.chdir("../foldx5Linux64.tar_/")
				
				print(os.listdir)
				#os.system("chmod +x ./foldx_20231231")
				#sys.flush
				p2=subprocess.Popen("./foldx --command=AnalyseComplex --pdb-dir=../"+randname+" --pdb="+pdb_id_up+".pdb --output-dir=../"+randname+" --complexWithDNA=True", shell=True)
				p2.wait()
				fold_par=[]
				fold_val=[]
				fold_dict={}
				fold_dict={}
				try:
					for f in glob.glob('../'+randname+'/Interaction_'+pdb_id_up+'*.fxout'):
						#print(f)
						with open(f) as file:
							lis=file.readlines()
							#print(lis)
							par=lis[-2].split("\t")
							val=lis[-1].split("\t")
							for fo in range(len(val)):
									fold_dict[par[fo]]=val[fo]
						print(fold_dict)
					enegyw=float(fold_dict['Van der Waals'])
					print(energyw)
				except:
					class NonHetSelect(Select):
						def accept_residue(self, residue):
							return 1 if residue.id[0] == " " else 0

					pdb = PDBParser().get_structure(pdb_id_up, "../"+randname+"/"+pdb_id_up+".pdb")
					io = PDBIO()
					io.set_structure(pdb)
					io.save("../"+randname+"/non"+pdb_id_up+".pdb", NonHetSelect())
					try:
						p2=subprocess.Popen("./foldx --command=AnalyseComplex --pdb-dir=../"+randname+" --pdb=non"+pdb_id_up+".pdb --output-dir=../"+randname+" --complexWithDNA=True",shell=True)
						p2.wait()
						for f in glob.glob('../'+randname+'/Interaction_'+pdb_id_up+'*.fxout'):
							with open(f) as file:
								lis=file.readlines()
								#print(lis)
								par=lis[-2].split("\t")
								val=lis[-1].split("\t")
								for fo in range(len(val)):
										fold_dict[par[fo]]=val[fo]
							print(fold_dict)
						enegyw=float(fold_dict['Van der Waals'])
					except:
						print("check PDB ID, problem with foldx")
						exit()
				p2=subprocess.Popen("./foldx --command=AnalyseComplex --pdb-dir=../"+randname+" --pdb="+pdb_id_up+"_"+mut1+".pdb --output-dir=../"+randname+" --complexWithDNA=True",shell=True)
				p2.wait()
				fold_par=[]
				fold_val=[]
				fold_dict={}
				fold_dict={}
				try:
					for f in glob.glob('../'+randname+'/Interaction_'+pdb_id_up+"_"+mut1+'*.fxout'):
						#print(f)
						with open(f) as file:
							lis=file.readlines()
							#print(lis)
							par=lis[-2].split("\t")
							val=lis[-1].split("\t")
							for fo in range(len(val)):
									fold_dict[par[fo]]=val[fo]
						print(fold_dict)
					enegym=float(fold_dict['Electrostatics'])
					vanm=float(fold_dict['Van der Waals'])
					print(vanm)
				except:
					class NonHetSelect(Select):
						def accept_residue(self, residue):
							return 1 if residue.id[0] == " " else 0

					pdb = PDBParser().get_structure(pdb_id_up, "../"+randname+"/"+pdb_id_up+"_"+mut1+".pdb")
					io = PDBIO()
					io.set_structure(pdb)
					io.save("../"+randname+"/non"+pdb_id_up+"_"+mut1+".pdb", NonHetSelect())
					try:
						p2=subprocess.Popen("./foldx --command=AnalyseComplex --pdb-dir=../"+randname+" --pdb=non"+pdb_id_up+"_"+mut1+".pdb --output-dir=../"+randname+" --complexWithDNA=True",shell=True)
						p2.wait()	
						for f in glob.glob('../'+randname+'/Interaction_'+pdb_id_up+"_"+mut1+'*.fxout'):
						#print(f)
							with open(f) as file:
								lis=file.readlines()
								#print(lis)
								par=lis[-2].split("\t")
								val=lis[-1].split("\t")
								for fo in range(len(val)):
										fold_dict[par[fo]]=val[fo]
							print(fold_dict)
						enegym=float(fold_dict['Electrostatics'])
						vanm=float(fold_dict['Van der Waals'])
					except:
						print("<center><div style='width:1000px;height:1000px;border-top:solid black;font-size:30px;color:red;size = '+2''>")
						print("check PDB ID, problem with foldx")
						print("</div>")
						exit()
				print(enegym,enegyw)
				vanm=vanm-enegyw
				os.chdir("../"+randname)
	#***********************************************************************************************************************************************************************************************'''
				prot_chain=[]
				dna_chain=[]
				with open("apo_"+pdb_id_up+".pdb") as file:
					for rows in file.readlines():
						if rows[0:4]=='ATOM':
							x=rows[21].strip()
							if not x=='':
								prot_chain.append(x)
				with open("dna_"+pdb_id_up+".pdb") as file:
					for rows in file.readlines():
						if rows[0:4]=='ATOM':
							x=rows[21].strip()
							if not x=='':
								dna_chain.append(x)	
				dna_chain=list(set(dna_chain))
				prot_chain=list(set(prot_chain))
				import urllib.request 
				class Protein_RNA_ineractions:
					def __init__(self, pdb_file,prot_chain='A',rna_chain='B'):
						self.pdb_file = pdb_file
						self.prot_chain = prot_chain
						self.rna_chain = rna_chain
						self.pattern ='^ATOM.{16}'
					def f6_proteinRNAcontact2(self,pdb,ppp,rrr,dist_cutoff=3.5):
						warnings.simplefilter('ignore', PDBConstructionWarning)
						warnings.simplefilter('ignore', FutureWarning)
						int_df1 = pd.DataFrame()
						flag = 0
						parser = PDB.PDBParser()
						structure = parser.get_structure("pdb", pdb)
						model = structure[modd]
						prot_chain = model[self.prot_chain] 
						rna_chain = model[self.rna_chain]
						nal1 = ['DA','DG','DC','DT']
						pal1 = ['ALA','ARG','ASN','ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET','PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL']
						c1 = [str(x).split()[1] for x in list(prot_chain.get_residues())]
						c2 = [str(x).split()[1] for x in list(rna_chain.get_residues())]
						checkp = set(c1).intersection(set(nal1))
						checkn = set(c2).intersection(set(pal1))
						if (len(checkp) > 0):
							print("check the chains of pdb file "+self.pdb_file+" error in protein or RNA molecule\n See protein set "+str(checkp))
							flag = 1
							#return int_df1, flag
						if (len(checkn) >= 2):
							print("check the chains of pdb file "+self.pdb_file+" error in protein or RNA molecule\n See na set "+(str(checkn)))
							flag = 1
							#return int_df1, flag
						v=1
						print("")
						for prot_res in prot_chain:
							if prot_res.resname in d1:
								for prot_atoms in prot_res:
									for rna_res in rna_chain:
										rna_resname = rna_res.resname
										for rna_atoms in rna_res:
											distance = prot_atoms-rna_atoms
											print("")
											if (distance<= 6):
												dict1 = {'distance':distance, 'na_atm':rna_atoms.get_full_id()[4][0], 'na_atmno':rna_atoms.get_serial_number(),'na_res':rna_res.resname, 'na_resno':rna_atoms.get_full_id()[3][1], 'na_coord':rna_atoms.get_coord(), 'prot_atm':prot_atoms.get_full_id()[4][0],'prot_atmno':prot_atoms.get_serial_number(), 'prot_res':prot_res.resname, 'prot_resno':prot_atoms.get_full_id()[3][1],'prot_coord':prot_atoms.get_coord()}
												int_df1 = int_df1.append(dict1,ignore_index=True)
												v=0
												
						if v==0:
							df_inter=pd.DataFrame(int_df1)
							#b1 = [x.strip() in nal1 for x in int_df1['na_res']]
							#temp1 = int_df1[b1]
							#b2 = [x.strip() in pal1 for x in temp1['prot_res']]
							#df_inter = temp1[b2]
							
						#else:
						#	df_inter=pd.DataFrame(int_df1)
						#print(df_inter)
						return df_inter
					def f8_interaction_type (self, df_inter):
						int_dict = {'CO':0,'OC':0,'NO':0,'ON':0}
						ppppp=['CO','OC','NO','ON','CP','NP','NN','CN','CC','NC','OO','OP','SP','SO','SC','SN']
						print(df_inter)
						temp_ptr = open('temp.txt','w')
						for index, dfrow in df_inter.iterrows():
							temp_ptr.write('\n'+dfrow["prot_atm"]+'\t'+dfrow["na_atm"])
							in_t = dfrow["prot_atm"][0:1]+dfrow["na_atm"][0:1]
							if in_t in int_dict:
								int_dict[in_t] += 1
							else:
								if not 'H' in in_t:# and in_t in ppppp:
									int_dict.update({in_t:1})
						temp_ptr.close()
						return int_dict
				
				aa_param = pd.read_csv('aa_20vdrch.csv')
				na_param = pd.read_csv('dna_4vdrch.csv')
				res_bind_count=[]	
				atom_count=[]
				scsc=[]
				catom=0
				bind=[]
				tot=[]
				cn_count,sc_count,nn_count,on_count,co_count=[],[],[],[],[]
				scm_count,snm_count,cnm_count=[],[],[]
				totm=[]
				
				for i in prot_chain:
					for j in dna_chain:
						inst2 = Protein_RNA_ineractions(pdb_id_up+'.pdb', prot_chain=i,rna_chain=j)
						df_inter=inst2.f6_proteinRNAcontact2(pdb=pdb_id_up+'.pdb',ppp=i,rrr=j)
						df_inter = pd.DataFrame(df_inter)
				
						print("")
						if len(df_inter.columns)>3:
							df_inter.to_csv(pdb_id_up+"_"+i[0]+"_"+j[0]+"_atom_interaction.csv")
							print("")
							atoms_involve = inst2.f8_interaction_type(df_inter)
							print("")
							df_at=pd.Series(atoms_involve).to_frame()
							df_at.columns=['count']
							df_at.to_csv(pdb_id_up+"_"+i+"_"+j+"_atom_count.csv")
							tot.append(df_at['count'].sum())
							#OP', 'NC1', 'Incl', 'CN1', 'OC1']
							if 'CN' in df_at.index:
								cn_count.append(int(df_at.loc[['CN']].values))#/df_at['count'].sum())	
							print("")
						df_inter=inst2.f6_proteinRNAcontact2(pdb=pdb_id_up+"_"+mut1+'.pdb',ppp=i,rrr=j)
						df_inter = pd.DataFrame(df_inter)
						print("")
						if len(df_inter.columns)>3:
							df_inter.to_csv("mut_"+pdb_id_up+"_"+mut1+"_"+i[0]+"_"+j[0]+"_atom_interaction.csv")
							print("")
							atoms_involve = inst2.f8_interaction_type(df_inter)
							print("")
							df_at=pd.Series(atoms_involve).to_frame()
							df_at.columns=['count']
							df_at.to_csv("mut_"+pdb_id_up+"_"+mut1+"_"+i+"_"+j+"_atom_count.csv")
							totm.append(df_at['count'].sum())
							if 'SO' in df_at.index:
								scm_count.append(int(df_at.loc[['SO']].values))#/df_at['count'].sum())
							if 'SN' in df_at.index:
								snm_count.append(int(df_at.loc[['SN']].values))#/df_at['count'].sum())
							if 'NC' in df_at.index:
								cnm_count.append(int(df_at.loc[['NC']].values))#/df_at['count'].sum())
							print("")
				fold_energy_ion=0
				scm=sum(scm_count)/sum(totm)
				cnw=sum(cn_count)/sum(tot)
				print(cn_count)
				print(cnm_count)
				print(tot)
				print(totm)
				print(cnw)
				cnm=sum(cnm_count)/sum(totm)
				print(cnm)
				cndiff=cnm-cnw
				snm_count=sum(snm_count)
				elec=0
				atom_count=0
				fold_vdw=0
				close=[]
				parser = PDB.PDBParser()
				structure = parser.get_structure("pdb", pdb_id_up+'.pdb')
				model = structure[modd]
				for chainpp in prot_chain:
					chainp = model[chainpp] 
					print(len(chainp))
					print(d1[chainp[int(mut[2])].get_resname()])
					if len(chainp)>=int(mut[2]):
						if d1[chainp[int(mut[2])].get_resname()]!=mut[0]:
							if chainpp in prot_chain:
								prot_chain.remove(chainpp)
								print("removed_chain:"+chainpp)
								print("********************")
							#print(ii)
					else:
						if chainp in prot_chain:
							prot_chain.remove(chainpp)
							print("removed_chainlll:"+chainp)
							print("********************")
							#print(ii)
				print(prot_chain)
				for c in prot_chain:
					#print(df["pdb"][i])
					c=c.strip()
					#try:
					pmolecule = bg.Pmolecule(pdb_id_up+".pdb")
					# biopython molecule structural model
					mol_model = pmolecule.model
					#print(mol_model)
					# networkx graph, by default 5 angstrom
					G = pmolecule.network(cutoff=10)
					#print(df["mut"][i])
					#print(G.nodes())
					#print(c+df["selected"][i][1:-1])
					#print(df["selected"])
					#print(df["chain"][i]+df["mut"][i][1:-1])
					if c+mut1[1:-1] in G.nodes():
						x=c+mut1[1:-1]
						print(x)
					close.append(nx.closeness_centrality(G)[x])
				close=sum(close)
				
				#close=0
				#print(res_pot_mut)			
				from sklearn.pipeline import make_pipeline
				from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
				from scipy.stats import pearsonr, spearmanr
				import joblib
				from sklearn.svm import SVR
				from sklearn.preprocessing import StandardScaler
				dataset_path = '../train_new.csv'

				dataframex = pd.read_csv(dataset_path)
				dataframex.columns = dataframex.columns.str.replace("ddg_y", "ddg")
				dataframex=dataframex.loc[(dataframex["ddg"]>=-7)&(dataframex["ddg"]<=7)]
				dataframex=dataframex.loc[dataframex['strand_y']=='Single']        	
				combo=['CN_wild_1_diff', 'Electrostatics_mut', 'SC_mut_1', 'SN_mutant', 'Van der Waals_diff','close']
				# Assuming 'X' contains your features, 'exp' is the target variable
				X = dataframex[list(combo)].values
				y = dataframex.iloc[:, 29].values
			
				# Create and train the GradientBoostingRegressor model with tuning conditions and a random seed
				model = LR = make_pipeline(StandardScaler(), SVR(C= 5.0, epsilon=0.2,gamma='auto',kernel= 'rbf'))
				model.fit(X, y)

				# Make predictions on the same dataset
				predictions = model.predict(X)
				pdb=dataframex["pdb_y"].tolist()
				# Calculate Mean Absolute Error (MAE)
				mae = mean_absolute_error(y, predictions)

				# Calculate Pearson correlation and its p-value
				pearson_corr, p_value_pearson = pearsonr(y, predictions)
				#for kk in range(len(y)):
				#	print(y[kk], predictions[kk],pdb[kk])
				#print(ii)
				df=pd.DataFrame({'pdb':dataframex["pdb_selected_new"].tolist(),'y':y,'yp':predictions})
				df.to_csv(r"prediction.csv")
				print(pearson_corr,mae)
				#print(ii)
				# Save the trained model to a file
				joblib.dump(model, 'trained_model.pkl')

				# Load the trained model from the file
				loaded_model = joblib.load('trained_model.pkl')

				# Function to make predictions
				def predict(features):
					
					return loaded_model.predict([features])
				
				# Example usage
				#print(cow,inter_diff,nn,nom,on,opw,delsc,cv_diff,diff_area,hse_w,infor_per_pos,nt_aa,res_pot)
				#print(ii)
				print(cndiff,enegym,scm,snm_count,vanm,close)
				#print(ii)
				new_features = [cndiff,enegym,scm,snm_count,vanm,close]#       delsc, nn, inter_diff, infor_per_pos, diff_area, nom, on, hse_w, nt_aa, cv_diff, cow,res_pot,res_pot_mut]
				#new_features = [opw, delsc, nn, inter_diff, infor_per_pos, diff_area, nom, on, hse_w, nt_aa, cv_diff, cow,res_pot,res_pot_mut]
				predictions = predict(new_features)
				predictions = predictions[0]
				predval = predictions
				
				# Determine the nature of affinity change
				if float(predval) >= 0:
					affinity_change = "Decrease"
				else:
					affinity_change = "Increase"	

				#predictions="%.2f" % predictions
				resultout.write(mut_ind)
				resultout.write("\t")
				resultout.write(str(round(predval,4)))
				resultout.write("\t")
				if float(predval)>0:
					resultout.write("Decreasing affinity")
				if float(predval)<0:
					resultout.write("Increasing affinity")
				if float(predval)==0:
					resultout.write("No change in affinity")	
				resultout.write(str("\n"))
				#predval=-5.86507871e+00*float(fold_energy_ion)+3.11970945e+00*float(elec)+8.84807513e-04*float(atom_count)+4.96708922e-01*float(fold_vdw)-8.738514288740806
				#predval1="%.2f" % predval
				#resultout.write(mut_ind)
				#resultout.write("\t")
				#resultout.write(str(predval1))
				#resultout.write("\t")
				#if predval>0:
				#		resultout.write("Decreasing affinity")
				#if predval<0:
				#	resultout.write("Increasing affinity")
				#if predval==0:
				#	resultout.write("No change in affinity")	
				#resultout.write(str("\n"))	
			if strand=="Double":
				print(strand)
				df2=pd.read_csv(r"../49_properties_normalizedValues.csv")
				d = {'CYS': 'C', 'ASP': 'D', 'SER': 'S', 'GLN': 'Q', 'LYS': 'K',
				     'ILE': 'I', 'PRO': 'P', 'THR': 'T', 'PHE': 'F', 'ASN': 'N',
				     'GLY': 'G', 'HIS': 'H', 'LEU': 'L', 'ARG': 'R', 'TRP': 'W',
				     'ALA': 'A', 'VAL':'V', 'GLU': 'E', 'TYR': 'Y', 'MET': 'M'}
				data={}
				for j in range(len(df2["Property"])):
					for k in df2.columns[1:]:
						if not j in data:
							data[j]={}
						data[j][d[k.upper()]]=df2.iloc[j][k]
				print(data)
				res=mut1[0]
				res2=mut1[-1]
				#if df["mutation"][i]=="mut":
					#res=df["mut"][i][-1]
					#res2=df["mut"][i][0]
				print(res)
				w1=data[37][res]
				w2=data[41][res2]
				m1=data[37][res2]
				diff=w1-m1
				print(w2,diff)
				#os.system("./x3dna-dssr --analyze -i="pdb_id_up+"_"+mut1+'.pdb'".pdb -o="+pdb_id_up+"_"+mut1+".out")
				os.system("./x3dna-dssr --get-hbond --json -i="+pdb_id_up+".pdb -o=hbond_"+pdb_id_up+"_"+mut1+".out")

				df1=pd.read_json("hbond_"+pdb_id_up+"_"+mut1+".out")
				df1=pd.DataFrame(dict(df1["hbonds"]))
				df1=df1.T
				df1.to_csv("csv_hbond_"+pdb_id_up+"_"+mut1+".out")
				df=pd.read_csv("csv_hbond_"+pdb_id_up+"_"+mut1+".out")
				#data["nt"].append(len(df.loc[df["residue_pair"]=="nt:nt"]))
				#data["nt:aa"].append(len(df.loc[df["residue_pair"]=="nt:aa"]))
				aa=len(df.loc[df["residue_pair"]=="aa:aa"])
				print(aa)
				prot_chain=[]
				dna_chain=[]
				with open("apo_"+pdb_id_up+".pdb") as file:
					for rows in file.readlines():
						if rows[0:4]=='ATOM':
							x=rows[21].strip()
							if not x=='':
								prot_chain.append(x)
				with open("dna_"+pdb_id_up+".pdb") as file:
					for rows in file.readlines():
						if rows[0:4]=='ATOM':
							x=rows[21].strip()
							if not x=='':
								dna_chain.append(x)	
				dna_chain=list(set(dna_chain))
				prot_chain=list(set(prot_chain))
				class Protein_RNA_ineractions:
					def __init__(self, pdb_file,prot_chain='A',rna_chain='B'):
						self.pdb_file = pdb_file
						self.prot_chain = prot_chain
						self.rna_chain = rna_chain
						self.pattern ='^ATOM.{16}'
					def f6_proteinRNAcontact2(self,pdb,ppp,rrr,dist_cutoff=3.5):
						warnings.simplefilter('ignore', PDBConstructionWarning)
						warnings.simplefilter('ignore', FutureWarning)
						int_df1 = pd.DataFrame()
						flag = 0
						parser = PDB.PDBParser()
						structure = parser.get_structure("pdb", pdb)
						model = structure[modd]
						prot_chain = model[self.prot_chain] 
						rna_chain = model[self.rna_chain]
						nal1 = ['DA','DG','DC','DT']
						pal1 = ['ALA','ARG','ASN','ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET','PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL']
						c1 = [str(x).split()[1] for x in list(prot_chain.get_residues())]
						c2 = [str(x).split()[1] for x in list(rna_chain.get_residues())]
						checkp = set(c1).intersection(set(nal1))
						checkn = set(c2).intersection(set(pal1))
						if (len(checkp) > 0):
							print("check the chains of pdb file "+self.pdb_file+" error in protein or RNA molecule\n See protein set "+str(checkp))
							flag = 1
							#return int_df1, flag
						if (len(checkn) >= 2):
							print("check the chains of pdb file "+self.pdb_file+" error in protein or RNA molecule\n See na set "+(str(checkn)))
							flag = 1
							#return int_df1, flag
						v=1
						print("")
						for prot_res in prot_chain:
							if prot_res.resname in d1:
								for prot_atoms in prot_res:
									for rna_res in rna_chain:
										rna_resname = rna_res.resname
										for rna_atoms in rna_res:
											distance = prot_atoms-rna_atoms
											print("")
											if (distance<= 6):
												dict1 = {'distance':distance, 'na_atm':rna_atoms.get_full_id()[4][0], 'na_atmno':rna_atoms.get_serial_number(),'na_res':rna_res.resname, 'na_resno':rna_atoms.get_full_id()[3][1], 'na_coord':rna_atoms.get_coord(), 'prot_atm':prot_atoms.get_full_id()[4][0],'prot_atmno':prot_atoms.get_serial_number(), 'prot_res':prot_res.resname, 'prot_resno':prot_atoms.get_full_id()[3][1],'prot_coord':prot_atoms.get_coord()}
												int_df1 = int_df1.append(dict1,ignore_index=True)
												v=0
												
						if v==0:
							df_inter=pd.DataFrame(int_df1)
							#b1 = [x.strip() in nal1 for x in int_df1['na_res']]
							#temp1 = int_df1[b1]
							#b2 = [x.strip() in pal1 for x in temp1['prot_res']]
							#df_inter = temp1[b2]
							
						#else:
						#	df_inter=pd.DataFrame(int_df1)
						#print(df_inter)
						return df_inter
					def f8_interaction_type (self, df_inter):
						int_dict = {'CO':0,'OC':0,'NO':0,'ON':0}
						ppppp=['CO','OC','NO','ON','CP','NP','NN','CN','CC','NC','OO','OP','SP','SO','SC','SN']
						print(df_inter)
						temp_ptr = open('temp.txt','w')
						for index, dfrow in df_inter.iterrows():
							temp_ptr.write('\n'+dfrow["prot_atm"]+'\t'+dfrow["na_atm"])
							in_t = dfrow["prot_atm"][0:1]+dfrow["na_atm"][0:1]
							if in_t in int_dict:
								int_dict[in_t] += 1
							else:
								if not 'H' in in_t:# and in_t in ppppp:
									int_dict.update({in_t:1})
						temp_ptr.close()
						return int_dict
				
				aa_param = pd.read_csv('aa_20vdrch.csv')
				na_param = pd.read_csv('dna_4vdrch.csv')
				res_bind_count=[]	
				atom_count=[]
				scsc=[]
				catom=0
				bind=[]
				tot=[]
				np_count,sc_count,nn_count,on_count,co_count=[],[],[],[],[]
				scm_count,npm_count,cnm_count=[],[],[]
				totm=[]
				for i in prot_chain:
					for j in dna_chain:
						inst2 = Protein_RNA_ineractions(pdb_id_up+'.pdb', prot_chain=i,rna_chain=j)
						df_inter=inst2.f6_proteinRNAcontact2(pdb=pdb_id_up+'.pdb',ppp=i,rrr=j)
						df_inter = pd.DataFrame(df_inter)
				
						print("")
						if len(df_inter.columns)>3:
							df_inter.to_csv(pdb_id_up+"_"+i[0]+"_"+j[0]+"_atom_interaction.csv")
							print("")
							atoms_involve = inst2.f8_interaction_type(df_inter)
							print("")
							df_at=pd.Series(atoms_involve).to_frame()
							df_at.columns=['count']
							df_at.to_csv(pdb_id_up+"_"+i+"_"+j+"_atom_count.csv")
							tot.append(df_at['count'].sum())
							#OP', 'NC1', 'Incl', 'CN1', 'OC1']
							if 'NP' in df_at.index:
								np_count.append(int(df_at.loc[['NP']].values))#/df_at['count'].sum())	
							if 'ON' in df_at.index:
								on_count.append(int(df_at.loc[['ON']].values))#/df_at['count'].sum())	
							if 'SC' in df_at.index:
								sc_count.append(int(df_at.loc[['SC']].values))#/df_at['count'].sum())	
							print("")
						df_inter=inst2.f6_proteinRNAcontact2(pdb=pdb_id_up+"_"+mut1+'.pdb',ppp=i,rrr=j)
						df_inter = pd.DataFrame(df_inter)
						print("")
						if len(df_inter.columns)>3:
							df_inter.to_csv("mut_"+pdb_id_up+"_"+mut1+"_"+i[0]+"_"+j[0]+"_atom_interaction.csv")
							print("")
							atoms_involve = inst2.f8_interaction_type(df_inter)
							print("")
							df_at=pd.Series(atoms_involve).to_frame()
							df_at.columns=['count']
							df_at.to_csv("mut_"+pdb_id_up+"_"+mut1+"_"+i+"_"+j+"_atom_count.csv")
							totm.append(df_at['count'].sum())
							if 'NC' in df_at.index:
								cnm_count.append(int(df_at.loc[['NC']].values))#/df_at['count'].sum())
							if 'OO' in df_at.index:
								npm_count.append(int(df_at.loc[['OO']].values))#/df_at['count'].sum())
							if 'SO' in df_at.index:
								scm_count.append(int(df_at.loc[['SO']].values))#/df_at['count'].sum())
							print("")
				
				
				scw=sum(sc_count)
				scm=sum(scm_count)
				sc_diff=scm-scw
				cnm=sum(cnm_count)/sum(totm)
				on=sum(on_count)
				npm=sum(npm_count)/sum(totm)
				npw=sum(np_count)/sum(tot)
				np_diff=npm-npw
				print("****************iiii")
				print(len(totm))
				print(sc_diff,on,np_diff,cnm)
				p3=subprocess.Popen("./hbplus "+pdb_id_up+".pdb",  shell=True)
				p3.wait()
				p3=subprocess.Popen("./hbplus "+pdb_id_up+"_"+mut1+".pdb",  shell=True)
				p3.wait()
				donor=0
				donorm=0
				for cha in prot_chain:
					cha=cha.strip()
					with open(pdb_id_up+".hb2") as file:
						for j in file.readlines():
							do=0
							a=0
							if "dist" in j:
								k=0
							if k==0:
								j=j.split()
								#print(j[0])
								#print(j[2])
								#print(cha+f'{int(df["pdb_selected_new"][i].split("_")[1][1:-1]):04}')

								#print(cha+f'{int(df["mut"][i][1:-1]):04}'+"-"+[k for k, v in d.items() if v ==df["mut"][i][0]][0])
								if str(j[0])==str(cha+f'{int(mut1[1:-1]):04}'+"-"+[k for k, v in d.items() if v ==mut1[0].upper()][0]):
									print(cha+f'{int(mut1[1:-1]):04}')
									donor=donor+1
									do=1
					with open(pdb_id_up+"_"+mut1+".hb2") as file:
						for j in file.readlines():
							do=0
							a=0
							if "dist" in j:
								k=0
							if k==0:
								j=j.split()
								#print(j[0])
								#print(j[2])
								#print(cha+f'{int(df["pdb_selected_new"][i].split("_")[1][1:-1]):04}')

								#print(cha+f'{int(df["mut"][i][1:-1]):04}'+"-"+[k for k, v in d.items() if v ==df["mut"][i][0]][0])
								if str(j[0])==str(cha+f'{int(mut1[1:-1]):04}'+"-"+[k for k, v in d.items() if v ==mut1[-1].upper()][0]):
									print(cha+f'{int(mut1[1:-1]):04}')
									donorm=donorm+1
									do=1
				print(donorm-donor)
				print(donorm)
				print(donor)
				diff_donor=donorm-donor
				os.chdir("../foldx5Linux64.tar_/")
				
				print(os.listdir)
				#os.system("chmod +x ./foldx_20231231")
				#sys.flush
				p2=subprocess.Popen("./foldx --command=AnalyseComplex --pdb-dir=../"+randname+" --pdb="+pdb_id_up+".pdb --output-dir=../"+randname+" --complexWithDNA=True", shell=True)
				p2.wait()
				fold_par=[]
				fold_val=[]
				fold_dict={}
				fold_dict={}
				try:
					for f in glob.glob('../'+randname+'/Interaction_'+pdb_id_up+'*.fxout'):
						#print(f)
						with open(f) as file:
							lis=file.readlines()
							#print(lis)
							par=lis[-2].split("\t")
							val=lis[-1].split("\t")
							for fo in range(len(val)):
									fold_dict[par[fo]]=val[fo]
						print(fold_dict)
					helix_dipole=float(fold_dict['helix dipole'])
					#print(energyw)
					print("***************************************")
				except:
					class NonHetSelect(Select):
						def accept_residue(self, residue):
							return 1 if residue.id[0] == " " else 0

					pdb = PDBParser().get_structure(pdb_id_up, "../"+randname+"/"+pdb_id_up+".pdb")
					io = PDBIO()
					io.set_structure(pdb)
					io.save("../"+randname+"/non"+pdb_id_up+".pdb", NonHetSelect())
					try:
						p2=subprocess.Popen("./foldx --command=AnalyseComplex --pdb-dir=../"+randname+" --pdb=non"+pdb_id_up+".pdb --output-dir=../"+randname+" --complexWithDNA=True",shell=True)
						p2.wait()
						for f in glob.glob('../'+randname+'/Interaction_'+pdb_id_up+'*.fxout'):
							with open(f) as file:
								lis=file.readlines()
								#print(lis)
								par=lis[-2].split("\t")
								val=lis[-1].split("\t")
								for fo in range(len(val)):
										fold_dict[par[fo]]=val[fo]
							print(fold_dict)
						helix_dipole=float(fold_dict['helix dipole'])
						print("***************************************")
					except:
						print("check PDB ID, problem with foldx")
						print("***************************************")
						exit()
				p2=subprocess.Popen("./foldx --command=AnalyseComplex --pdb-dir=../"+randname+" --pdb="+pdb_id_up+"_"+mut1+".pdb --output-dir=../"+randname+" --complexWithDNA=True",shell=True)
				p2.wait()
				fold_par=[]
				fold_val=[]
				fold_dict={}
				fold_dict={}
				try:
					for f in glob.glob('../'+randname+'/Summary_'+pdb_id_up+"_"+mut1+'*.fxout'):
						#print(f)
						with open(f) as file:
							lis=file.readlines()
							#print(lis)
							par=lis[-2].split("\t")
							val=lis[-1].split("\t")
							for fo in range(len(val)):
									fold_dict[par[fo]]=val[fo]
						print(fold_dict)
					stab=float(fold_dict['StabilityGroup2\n'])
					print("***************************************")
				#vanm=float(fold_dict['Van der Waals'])
				#print(vanm)
				
				except:
					class NonHetSelect(Select):
						def accept_residue(self, residue):
							return 1 if residue.id[0] == " " else 0

					pdb = PDBParser().get_structure(pdb_id_up, "../"+randname+"/"+pdb_id_up+"_"+mut1+".pdb")
					io = PDBIO()
					io.set_structure(pdb)
					io.save("../"+randname+"/non"+pdb_id_up+"_"+mut1+".pdb", NonHetSelect())
					try:
						p2=subprocess.Popen("./foldx --command=AnalyseComplex --pdb-dir=../"+randname+" --pdb=non"+pdb_id_up+"_"+mut1+".pdb --output-dir=../"+randname+" --complexWithDNA=True",shell=True)
						p2.wait()	
						for f in glob.glob('../'+randname+'/Summary_'+pdb_id_up+"_"+mut1+'*.fxout'):
						#print(f)
							with open(f) as file:
								lis=file.readlines()
								#print(lis)
								par=lis[-2].split("\t")
								val=lis[-1].split("\t")
								for fo in range(len(val)):
										fold_dict[par[fo]]=val[fo]
							print(fold_dict)
						stab=float(fold_dict['StabilityGroup2\n'])
						print("***************************************")
						#vanm=float(fold_dict['Van der Waals'])
					except:
						print("check PDB ID, problem with foldx")
						print("***************************************")
						exit()
				
				#print(enegym,enegyw)
				#vanm=vanm-enegyw
				print(stab)
				print(helix_dipole)
				os.chdir("../"+randname)
				#print(iii)
				#close=0
				#print(res_pot_mut)			
				from sklearn.pipeline import make_pipeline
				from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
				from scipy.stats import pearsonr, spearmanr
				import joblib
				from sklearn.svm import SVR
				from sklearn.preprocessing import StandardScaler
				dataset_path = '../train_new.csv'

				dataframex = pd.read_csv(dataset_path)
				dataframex.columns = dataframex.columns.str.replace("ddg_y", "ddg")
				dataframex=dataframex.loc[(dataframex["ddg"]>=-7)&(dataframex["ddg"]<=7)]
				dataframex=dataframex.loc[dataframex['strand_y']=='Double']        	
				combo=['37.2', '41', 'CN_mut_1','NP_wild_1_diff', 'ON', 'SC_wild_diff', 'StabilityGroup2_mut', 'aa:aa_x','diff_donor','helix dipole']#combo=['CN_wild_1_diff', 'Electrostatics_mut', 'SC_mut_1', 'SN_mutant', 'Van der Waals_diff','close']
				# Assuming 'X' contains your features, 'exp' is the target variable
				X = dataframex[list(combo)].values
				y = dataframex.iloc[:, 29].values
			
				# Create and train the GradientBoostingRegressor model with tuning conditions and a random seed
				model = LR = make_pipeline(StandardScaler(), SVR(C= 5.0, epsilon=0.2,gamma='auto',kernel= 'rbf'))
				model.fit(X, y)

				# Make predictions on the same dataset
				predictions = model.predict(X)
				pdb=dataframex["pdb_y"].tolist()
				# Calculate Mean Absolute Error (MAE)
				mae = mean_absolute_error(y, predictions)

				# Calculate Pearson correlation and its p-value
				pearson_corr, p_value_pearson = pearsonr(y, predictions)
				#for kk in range(len(y)):
				#	print(y[kk], predictions[kk],pdb[kk])
				#print(ii)
				df=pd.DataFrame({'pdb':dataframex["pdb_selected_new"].tolist(),'y':y,'yp':predictions})
				df.to_csv(r"prediction.csv")
				print(pearson_corr,mae)
				#print(ii)
				# Save the trained model to a file
				joblib.dump(model, 'trained_model.pkl')

				# Load the trained model from the file
				loaded_model = joblib.load('trained_model.pkl')

				# Function to make predictions
				def predict(features):
					
					return loaded_model.predict([features])
				
				# Example usage
				#print(cow,inter_diff,nn,nom,on,opw,delsc,cv_diff,diff_area,hse_w,infor_per_pos,nt_aa,res_pot)
				#print(ii)
				print(diff,w2,cnm,np_diff,on,sc_diff,stab,aa,diff_donor,helix_dipole)
				#print(ii)
				new_features = [round(diff,2),w2,cnm,np_diff,on,sc_diff,stab,aa,diff_donor,helix_dipole]#       delsc, nn, inter_diff, infor_per_pos, diff_area, nom, on, hse_w, nt_aa, cv_diff, cow,res_pot,res_pot_mut]
				#new_features = [opw, delsc, nn, inter_diff, infor_per_pos, diff_area, nom, on, hse_w, nt_aa, cv_diff, cow,res_pot,res_pot_mut]
				predictions = predict(new_features)
				predictions = predictions[0]
				predval = predictions
				
				# Determine the nature of affinity change
				if float(predval) >= 0:
					affinity_change = "Decrease"
				else:
					affinity_change = "Increase"	

				#predictions="%.2f" % predictions
				resultout.write(mut_ind)
				resultout.write("\t")
				resultout.write(str(round(predval,4)))
				resultout.write("\t")
				if float(predval)>0:
					resultout.write("Decreasing affinity")
				if float(predval)<0:
					resultout.write("Increasing affinity")
				if float(predval)==0:
					resultout.write("No change in affinity")	
				resultout.write(str("\n"))
	

timetaken=timeit.default_timer() - start
print("check")
with open("result.py", "w") as polyout:
	print("ii")
	polyout.write("""#!/opt/websites/anaconda/envs/tf37/bin/python\nimport cgi\nimport cgitb; cgitb.enable()\nprint ('Content-Type: text/html\\r\\n')\n""")
	g=open("index.txt").readlines()
	for gg in g:
		gg=gg.rstrip()
		polyout.write("""print (\"\"\"{}\"\"\")""".format(gg))
		polyout.write("\n")
	polyout.write("""print ('<font face="Times New Roman" ><table id="customers">')""")
	polyout.write("\n")
	polyout.write("print ('<tr>')")
	polyout.write("\n")
	polyout.write("print ('<td><b>Time taken</b></td><td>{:.2f} seconds</td></td>')".format(timetaken))
	polyout.write("\n")
	polyout.write("print ('</tr>')")
	polyout.write("\n")
	polyout.write("print ('<tr>')")
	polyout.write("\n")
	polyout.write("print ('<td><b>Model type</b></td><td>"+strand+"</td>')")
	polyout.write("\n")
	polyout.write("print ('</tr>')")
	polyout.write("\n")
	polyout.write("print ('</table></font>')")
	polyout.write("\n")
	polyout.write("print ('<br/>')")
	polyout.write("\n")
	polyout.write("print ('<br/>')")
	polyout.write("\n")
	polyout.write("""print ('<font face="Times New Roman" ><table id="customers">')""")
	polyout.write("\n")
	polyout.write("print ('<tr>')")
	polyout.write("\n")
	polyout.write("print ('<td><b>Mutation</b></td><td><b>Predicted &Delta;&Delta;G (kcal/mol)</b></td><td><b>Effect of mutation</b></td>')")
	polyout.write("\n")
	polyout.write("print ('</tr>')")
	polyout.write("\n")
	f=open("result.txt").readlines()
	for mut in range(len(f)):
		mut=f[mut].split()
		polyout.write("print ('<tr>')")
		polyout.write("\n")
		polyout.write("print ('<td>{}</td><td>{}</td><td>{}</td>')".format(pdb_id_up+":"+mut[0].rstrip(),mut[1].rstrip(),mut[2].rstrip()))
		polyout.write("\n")
		polyout.write("print ('</tr>')")
		polyout.write("\n")
	
	polyout.write("print ('</table></font>')")
	polyout.write("\n")
	h=open("footer.txt").readlines()
	for hh in h:
		hh=hh.rstrip()
		polyout.write("""print (\"\"\"{}\"\"\")""".format(hh))
		polyout.write("\n")
		print("check")
print("</div>")
os.system("chmod +x result.py")
os.system("ls > remfile")

'''
redirectURL = "/cgi-bin/%s/result.py" % randname
print ('Content-Type: text/html\r\n')
print ('<html>')
print ('  <head>')
print ('	<meta http-equiv="refresh" content="0;url=%s" />' % redirectURL)
print ('	<title>You are going to be redirected</title>')

'''

redirectURL = "%s/result.py" % randname
print ('Content-Type: text/html\r\n')
print ('<html>')
print ('  <head>')
print ('	<meta http-equiv="refresh" content="0;url=%s" />' % redirectURL)
print('	<title>You are going to be redirected</title>')
'''
remfile=open("remfile").readlines()
for rf in remfile:
	rf=rf.rstrip()
	if rf =='molecules':
		os.rmdir('{}'.format(rf))
	elif rf =='autodock':
		shutil.rmtree('autodock')
	elif rf not in ['result.txt','result.py',"style4.css","vol_out.txt"]:
		os.remove('{}'.format(rf))
'''
#print ('	Redirecting... <a href="%s">Click here if you are not redirected</a>' % redirectURL)
print ('</body>')
print ('</html>')

########## common for all the classifications - end

















#! /usr/bin/env python
"""provides common functions of standard file I/O processing for direct use by MPL modules. Functions are callable directly and return processed results in specific spported data formats (string, numpy, nibabel, itk, csv).
    
    USAGE:
    import Plib_FileIO;
    aRes = Plib_FileIO.FunctionName(args,...)
    interactive:   to append MPL to python path: import sys; sys.path.append("$MSCip_HOME/scripts");  import Plib_FileIO;
    RELOAD:
    import importlib
    importlib.reload(Plib_FileIO)
    to setup an interactive stream logger only:
        [aLogHandlerID,aLog]= if log: log.initLogger('MyLogger',level='info', handlers='stream',mainlevel='debug')
         if log: log.logMsg(aLog,'Hi','info')
"""
import os
import time
import re
import shutil
import subprocess
import argparse
import datetime
import glob
import fnmatch
import numpy as np
import MLog

def logMsg(aLogger, aText, aStatus):
    if aLogger: aLogger.logMsg(aText, aStatus)

def addFileNameSuffix(fFileName,fSuffixString,**keywords):
    """adds a suffix at end of basename and keeps path and extension. returns string.
      fFileName: string with filename
      fSuffixString: string with suffix to append
      keywords:
            split  : regex pattern. If found, string to the right of pattern is discarded
            ext: replace extension with the one provided (default=None)
       """

    # ---------- defaults & keys
    aKPar = {'split': '',  # regex pattern to split at, discarding string to the right
             'ext': None # replace extension
            }
    if keywords:
        for xx in keywords: aKPar[xx] = keywords[xx]

    if not fSuffixString: return fFileName
    [ aFilePath,aFileRoot,aFileExt]=splitFileNameSuffix(fFileName)
    if aKPar['ext'] is not None: aFileExt=aKPar['ext']
    # we use * to indicate total replace
    if aKPar['split']=='*': return fSuffixString
    if aKPar['split']: aFileRoot=re.split(aKPar['split'], aFileRoot)[0] # split if pattern match is found
    # if fSuffixString contains no extension we keep the old one:
    # note that os.path.splitext(".ext") will return ".ext" as root, not as ext, hence to support replacing file extension only we need to explicitly prevent from adding the original extension also
    #if not fSuffixString.startswith(".") and not fSuffixExt: fSuffixExt=aFileExt
    aRes=os.path.join(aFilePath,aFileRoot+fSuffixString)
    if not '.' in fSuffixString: aRes+=aFileExt
    
    return aRes

def buildCmdLineParser(fDescription):
    """builds default commandline parser (argparse). Sets a collection of default options. returns parser object.
        
        See argparse for more details.
        fDescription: text to be listed as description when module is called w/o args or with --help
    """
    # note that the --optionName when adding an argument will define the object name (i.e. aCmdLine.optionName)"""
    # note that options that override config settings (oLogFile,ResDir), the default value must be set to None, otherwise
    # the config values are replaced with the default even if the caller does not specify a commandline arg:

    # adds default commandline arguments: (prog=None,
    aParserObj = argparse.ArgumentParser(description=fDescription,usage= '%(prog)s [options]',formatter_class=argparse.RawDescriptionHelpFormatter)
    aParserObj.add_argument('-l','--log', nargs=1, type=str, help='logfile name (overrides config settings); default=None ',default=None)
    aParserObj.add_argument('-p','--outpath', nargs=1, type=str, help='output path name (overrides config settings); default=None ',default=None)
    aParserObj.add_argument('-v','--verbose', action='store_true', help='verbose flag',default=False)
    aParserObj.add_argument('-c','--config',nargs=1, type=str,  help='config filename', default='')
    aParserObj.add_argument('-0','--lid',nargs=1, type=str,  help='log ID prefix', default='')

    aParserObj.add_argument('posargs', nargs='*', help='input file(s)')
    return aParserObj

def CSVTable(fModuleID,**keywords):
    """creates CSV (list) table with default header
    fModuleID= 2-element tuple or list with module name and description
    """

    fCommentTag='#'
    fpXML=''
    
    if keywords:
        if  'comment' in keywords: fCommentTag=keywords['comment']
        if  'pXML' in keywords: fpXML=keywords['pXML']


    aResTable=[[fCommentTag,fModuleID[0],versionString() ]]
    aResTable+=[[fCommentTag,'date', datetime.datetime.strftime(datetime.datetime.now(), '%Y-%m-%d %H:%M:%S')]]
    
    aResTable+=[[fCommentTag,'config',fpXML]]
    aResTable+=[[fCommentTag]]
    return aResTable

def fileFormatSupport(fExtension):
    """returns True if fExtension matches a supported file format
    returns list of supported types if called with fExtension=""
    """
    aSupport=['.nii','.nii.gz','.nrrd','.nhdr','.mhd','.mha']
    if not fExtension: return aSupport
    else: return fExtension in aSupport

def fileBaseNameRoot(fFileName, **keywords):
    """returns only root of filename, removes path and ALL extensions
    """
    fSubPattern='' # e.g fSubPattern= '[^a-zA-Z0-9_\-]+'
    fReplaceString=''
    
    if keywords:
        if  'sub' in keywords: fSubPattern=keywords['sub']
        if  'replacewith' in keywords: fReplaceString=keywords['replacewith']
    
    [ aFilePath,aFileRoot,aFileExt]=splitFileNameSuffix(fFileName)

    if fSubPattern:
        import re
        #aNonAlphaNumericFilterPattern = re.compile('[^a-zA-Z0-9_\-]+', re.UNICODE)
        aFileRoot=re.sub(fSubPattern,fReplaceString,aFileRoot)

    return aFileRoot

def is_Json(fFilename):
    """test if file is valid JSON format"""
    try: aBuf = readJson(fFilename)
    except: return False
    else: return True

def is_number(s):
    """test if string is a valid number, used to parse arguments that can be either text or a number"""
    try:
        float(s)
        return True
    except ValueError:
        return False

def EvalSubprocess(fCmdStr,  **keywords):
    """runs a subprocess as defined in fCmdStr and collects the result from stdout
    The encoding of the string returned by subprocess.communicate() depends on the environment and
    could be byte-strings, and is decoded using uencode keyword.
    returns tuple with (stdout, stderr)
    """
    import subprocess

    aKPar = {'log': None,
            'stdout': subprocess.PIPE, # specify standard stdout  file handles
            'stderr': subprocess.PIPE, # specify standard error file handles
            'shell': True, # run in separate shell, see subprocess.Popen for details
            'uencode': 'utf-8',  # converter to encode process result
            'env': None,  # environment, see subprocess.Popen for details
            'cwd': None,  # environment, see subprocess.Popen for details
             }

    if keywords:
        for xx in keywords: aKPar[xx] = keywords[xx]

    aSubProcObj = subprocess.Popen(fCmdStr, stdout=aKPar['stdout'],stderr=aKPar['stderr'],shell=aKPar['shell'])
    output=aSubProcObj.communicate()

    return ( output[0].decode(aKPar['uencode']),  output[1].decode(aKPar['uencode']) )


def MoveCopyLink(fSrcName,fDestName,fMode, touch=False, overwrite=True, log=None):
    """performs a move, copy, or link of fSrcName to fDestName, based on fMode option
    fMode: 'move', 'rename', 'symlink','symrellink', 'hardlink','copy'
   keywords:
        touch: flag to perform a touch on the file. some operations (symlink, move) will not set a new modification date. Use touch=true to enforce an update (default=True)
        overwrite: flag to overwrite file, if destination name already exits (default = True)
        label,color,tag (synonyms): macOS only: add color tag to fSrcName. Give color string (default ='')
    """

    # shutil.copy (and maybe others) will raise an Error, which in combination with an 'overwrite' flag will destroy the file if src and dest are the same. We catch this beforehand:
    if fDestName==fSrcName:
        if log: log.logMsg("matching src=dest. Ignoring %s of %s" %(fMode,fSrcName) ,'warning')
        return
    
    if os.path.exists(fDestName):
        if overwrite: aActionMsg='deleted'
        else: aActionMsg='not changed.'
        if log: log.logMsg("file exists %s -> %s: %s" %(fSrcName, fDestName,aActionMsg) ,'info')
        if overwrite:
            try:
                if log: log.logMsg( "deleting: %s" % (fDestName), 'debug')
                os.remove(fDestName)
            except:
                if log: log.logMsg("could not delete existing file %s " %(fDestName) ,'warning')
        else: return

    if 'symlink' in fMode:
        if log: log.logMsg( "creating symlink: %s -> %s" % (fSrcName, fDestName), 'debug')
        try: os.symlink(fSrcName, fDestName)
        except:
            if log: log.logMsg("could not create symlink  %s -> %s " %(fSrcName, fDestName) ,'warning')
    if 'symrellink' in fMode:
        if log: log.logMsg( "creating symrellink: %s -> %s" % (fSrcName, fDestName), 'debug')
        rel_path_src = os.path.relpath(fSrcName, os.path.dirname(fDestName))
        try: os.symlink(rel_path_src, fDestName)
        except:  
            if log: log.logMsg("could not create relative symlink  %s -> %s " %(rel_path_src, fDestName) ,'warning')

    if 'copy' in fMode:
        if log: log.logMsg( "copy: %s -> %s" % (fSrcName, fDestName), 'debug')
        try:
            if os.path.isdir(fSrcName):
                if os.path.isdir(fDestName):
                    # for safety reasons we do NOT offer deleting an exitsing directory tree
                    if log: log.logMsg( "copytree: destination dir exists (%s): cannot delete" % (fDestName), 'warning')
                    return
                shutil.copytree(fSrcName, fDestName, symlinks=True)
            else: shutil.copy(fSrcName, fDestName)

        except:
            if log: log.logMsg("could not copy  %s -> %s " %(fSrcName, fDestName) ,'warning')
    if 'hardlink' in fMode:
        if log: log.logMsg( "creating hardlink: %s -> %s" % (fSrcName, fDestName), 'debug')
        try:
            os.link(fSrcName, fDestName)
        except:
            if log: log.logMsg("could not create hard link  %s -> %s " %(fSrcName, fDestName) ,'warning')
    if 'move' in fMode or 'rename' in fMode:
        if log: log.logMsg( "moving: %s -> %s" % (fSrcName,fDestName), 'debug')
        try: shutil.move(fSrcName, fDestName)
        except:
            if log: log.logMsg("could not move  %s -> %s " %(fSrcName, fDestName) ,'warning')

    if 'touch' in fMode or touch:
        if log: log.logMsg( "executing: touch %s" % (fDestName), 'debug')
        if os.path.isdir(os.path.dirname(fDestName)): os.system('touch '+fDestName)


def readITKtransform( transform_file ):
    """read ITK format transform (text) file.
    """
    import numpy
    # read the transform
    transform = None
    with open( transform_file, 'r' ) as f:
        for line in f:
            if line.startswith( 'Parameters:' ): break


    with open( transform_file, 'r' ) as f:
        for line in f:
            
            # check for Parameters:
            if line.startswith( 'Parameters:' ):
                values = line.split( ': ' )[1].split( ' ' )
                
                # filter empty spaces and line breaks
                values = [float( e ) for e in values if ( e != '' and e != '\n' )]
                # create the upper left of the matrix
                transform_upper_left = numpy.reshape( values[0:9], ( 3, 3 ) )
                # grab the translation as well
                translation = values[9:]
            
            # check for FixedParameters:
            if line.startswith( 'FixedParameters:' ):
                values = line.split( ': ' )[1].split( ' ' )
                
                # filter empty spaces and line breaks
                values = [float( e ) for e in values if ( e != '' and e != '\n' )]
                # setup the center
                center = values

    # compute the offset
    offset = numpy.ones( 4 )
    for i in range( 0, 3 ):
        offset[i] = translation[i] + center[i];
        for j in range( 0, 3 ):
            offset[i] -= transform_upper_left[i][j] * center[i]
    # add the [0, 0, 0] line
    transform = numpy.vstack( ( transform_upper_left, [0, 0, 0] ) )
    # and the [offset, 1] column
    transform = numpy.hstack( ( transform, numpy.reshape( offset, ( 4, 1 ) ) ) )

    return transform

def readColormap(fFileName,log=None, scale=0, comment='#',delimiter=' ',alpha=None):
    """reads textfile with colormap, as csv or as Slicer ctbl
    # the Slicer ctbl file is space separated, has label first, followed by name and then RGBA values, scaled to 0-255
    # e.g. 2 whiteMatter 180 180 180 255
    """
    import numpy as np

    # ---- first read as CSV
    aCBuf = readCSV(fFileName, delimiter=delimiter, filter=comment)
    # --- try to detect format:
    # if a proper CSV, we have rows with multiple entries, else we try space
    if len(aCBuf[0])<3:
        if log: log.logMsg( 'could not read colormap file %s' %fFileName, 'error')
        return None

    # one of the columns may contain structure names:
    # ToDo: add support for numbers in structure names
    aAlphMatch=[re.match('[a-zA-Z]+',xx)!=None for xx in aCBuf[0]]
    aNNC=len(aCBuf[0])
    if aNNC<3:
        if log: log.logMsg( 'colormap syntax error: expecting at least 3 columns, but found only %i' %aNNC, 'error')

    aNameIndex=-1
    if any(aAlphMatch):
        aNameIndex=aAlphMatch.index(True)
        if aNameIndex != 1:
            if log: log.logMsg( 'colormap syntax error: expecting 3DSlicer format label names in column 1, but found in %i' %(aNameIndex), 'error')
        aLabelNamePairs=[ (xx[0],xx[1]) for xx in aCBuf]
        # first column (index 0) is the label value:
        aLabelVal=np.array([ xx[0] for xx in aCBuf]).astype(np.int16)
        aCMapBuf=np.zeros((1+np.max(aLabelVal),4),dtype=np.float32)
        for ii,xx in enumerate(aCBuf):
            try: aCMapBuf[aLabelVal[ii],:]=xx[2:6]
            except Exception as aErr:
                if log: log.logMsg( 'colormap syntax error: could not convert line %i: %s (%s)' %(ii,str(xx),aErr), 'error')

    else:
        # we expect direct RGBA values
        aCMapBuf = np.array(aCBuf).astype(np.float32)
        aLabelNamePairs=list(zip(list(range(aNNC)),['']*aNNC))

    if scale!=0:
        aMax=np.max(aCMapBuf)
        if log: log.logMsg( 'scaling colormap (max=%i) to new max %.2f' %(aMax,aKPar['scale']), 'info')

        aCMapBuf=scale*aCMapBuf/aMax

    return (aCMapBuf, aLabelNamePairs)

def readCSV(fFileName, openAs='r',delimiter=',',skipinitialspace=True,log=None,filter=None,quotechar=None,returnDict=False):
    """read standard CSV file into table. 
        keywords:
            returnDict: flag to return CSV as dictionary instead of table (default=False)
            comment: character to interpret as comment, i.e. lines starting with this character are ignored and not parsed further
            delimiter: character used as value delimiter (default = ',')
            open: string defining format for opening the file. 'rb' or 'rU', default ='rb'
            log: logger object
            filter: additional filter character: ignore lines that begin with the filter character (default=None)
            transpose: transpose table (switch rows & columns)
            skipinitialspace: treat multiple whitespaces as one
            returns table as list of lists, e.g. [['Me', 'You'], ['293', '219'], ['54', '13']]
    """
    import csv

    try:
        with open(fFileName, openAs) as aCSVfile:
            aCSVreader = csv.reader(aCSVfile, delimiter=delimiter, quotechar=quotechar,
                                    skipinitialspace=skipinitialspace)
            aRes=list(aCSVreader)
    except:
        if log: log.logMsg('could not read csv file %s. ' %fFileName,'error')
        return None

    #   manually remove quotation/filter lines (quotechar seems to break things above, so use is not recommended)
    if filter:
        aRes=[xx for xx in aRes if xx and not xx[0].startswith(filter)]

    if returnDict:
        # convert to dictionary with first row as key:
        aDict={}
        for aRow in aRes:
            if aRow:
                if len(aRow)>1:aDict[aRow[0]]=aRow[1:]
                else: aDict[aRow[0]]=[]
        aRes=aDict
    
    return aRes

def dictLookupRecursive(fDict,  fKeyList,value=None):
    """returns value (or None) of item in fDict with fKeyStr being a list of keys
    if value is not None the respective key will be set to value
    """
    if len(fKeyList)<1 or not isinstance(fDict, dict): return None
    if not fKeyList[0] in fDict: return None
    if len(fKeyList)==1:  return fDict[fKeyList[0]] if fKeyList[0] in fDict else value
    else: return dictLookupRecursive(fDict[fKeyList[0]],  fKeyList[1:],value=value)

def convert2UTF8(fInput):
    """for converting JSON unicode to string. Note: traverses dict via recursion"""
    import sys
    if isinstance(fInput, dict):
        return {convert2UTF8(key): convert2UTF8(value)  for key, value in list(fInput.items())}
    elif isinstance(fInput, list):
        return [convert2UTF8(element) for element in fInput]
    if not (sys.version_info > (3, 0)) and isinstance(fInput, str):
        return fInput.encode('utf-8')
    return fInput


def parseLabelString(fLabelString, **keywords):
    """converts csv string to list, expanding ranges unless suppressed

        keywords:
            'log':  logger object
            'expandRanges': True, expand string like '3-6' into '3,4,5,6'
            'mergeRanges': True, join ranges with rest of label list (vs.keep as () group)
            'separator': ',' character used to separate values in string
            'type': int, cast label to numeric type
            'sort': True : sort in ascending order
            'removeInvalids': True: remove labels that cannot be converted to numeric value
    """
    import re

    # ---------- defaults & keys
    aKPar = {'log': None,  # logger object
             'expandRanges': True,
             'mergeRanges': True,
             'separator': ',',
             'type': 'int',
             'sort': True,
             'removeInvalids': True
             }

    if keywords:
        for xx in keywords: aKPar[xx] = keywords[xx]

    if isinstance(fLabelString, (int, float)): return [fLabelString]

    if isinstance(fLabelString, list):
        aRes = []
        for xx in fLabelString: aRes+=parseLabelString(xx,**keywords)
        if aKPar['sort']: aRes.sort()
        return aRes

    aBuf = fLabelString.split(aKPar['separator'])
    if aKPar['type'] == 'str': return aBuf
    elif aKPar['type'] == 'auto':
        try: aVal = float(aBuf[0])
        except: return aBuf
        try: aVal = int(aVal)
        except: aType = float
        else: aType = int

    aMerge = []
    aPop = list(range(len(aBuf)))
    for ii, xx in enumerate(aBuf):
        try:
            aBuf[ii] = float(aBuf[ii])
        except:
            aRange = re.match('^([\-]*[0-9]+)\-([\-]*[0-9]+)', aBuf[ii])
            if not aRange:
                if aKPar['removeInvalids']: aPop.remove(ii)
            else:
                if aKPar['expandRanges']:
                    try:
                        aRangeList = list(range(int(float(aRange.group(1))), 1 + int(float(aRange.group(2)))))
                    except:
                        if aKPar['removeInvalids']: aPop.remove(ii)
                        continue
                else:
                    try:
                        aRangeList = (int(float(aRange.group(1))), int(float(aRange.group(2))))
                    except:
                        if aKPar['removeInvalids']: aPop.remove(ii)
                        continue
                if aKPar['mergeRanges']:
                    aMerge += aRangeList
                else:
                    aMerge.append(aRangeList)
                aPop.remove(ii)
        else:
            if aKPar['type'] == 'int': aBuf[ii] = int(aBuf[ii])
    # merge & pop
    aBuf = [aBuf[ii] for ii in aPop]

    if aKPar['sort']:
        aBuf.sort()
        aMerge.sort()

    if aKPar['mergeRanges']:
        if aKPar['sort']:
            return sorted(aBuf + aMerge)
        else:
            return aBuf + aMerge
    else:
        return (aBuf, aMerge)  # returns single labels & ranges separately
def getDefaultConfig(fModuleDoc):
    """get filename of matching default config for fModuleName"""
    aPath = os.path.dirname(os.path.dirname(fModuleDoc[0]))
    aModuleName = os.path.basename(fModuleDoc[0]).replace('.py','')
    aConfigFile = os.path.realpath(os.path.join(aPath,'config','config_%s.json'%aModuleName))
    if not os.path.isfile(aConfigFile):
        print ("error: no matching default config found for module ",aModuleName)
    return aConfigFile
def moduleInit(fModuleDoc,fRawArgs):
    """builds arg-parser, reads config and applies optarg overrides, performs input search, initializes logger
    returns config dict and log obj"""

    # --- initial arg parse
    # this looks only for log & config
    aParserObj, aCmdLineArgs = getStandardArgParser(fModuleDoc,fRawArgs)
    if not aCmdLineArgs: return None,None

    # if not config is provided, use the default from the repo:
    if not aCmdLineArgs.config: aCmdLineArgs.config = getDefaultConfig(fModuleDoc)

    # ---- setup logger
    # module name alone is unsuitable as logger name/ID: if module is called multiple times as part of pipeline we
    # end up with duplicate log entries, so we add a timestamp

    aModuleName=os.path.basename(fModuleDoc[0])
    if aCmdLineArgs.log:
        aLogfileName = buildOutputName(aCmdLineArgs.log,outname=aCmdLineArgs.log, outdir=aCmdLineArgs.outdir, makedir=True, warn=True)
    else: aLogfileName = None
    aTimeStamp = time.time()
    aLogID = "%s.%s"%(aCmdLineArgs.lid,aModuleName) if hasattr(aCmdLineArgs, 'lid') else aModuleName
    aLog = MLog.ModuleLogger(aLogID, file=aLogfileName, verbose=aCmdLineArgs.verbose)
    logMsg(aLog, "======= module: %s" % (aModuleName), 'info')
    logMsg(aLog, "CALL: %s" % ' '.join(aCmdLineArgs.sysargv), 'info')
    if aLogfileName: logMsg(aLog, "logging to file: %s" %aLogfileName, 'info')
    else: logMsg(aLog, "not logging to file", 'info')
    # --- read config

    try: aConfig = readConfig(aCmdLineArgs.config, verify=aModuleName, log=aLog)
    except: aConfig = None
    if not aConfig: return None,aLog
    aConfig['starttime'] = time.time()
    # --- add config keys to parser
    # --- add keys as cmdline args
    topclasses = ['input', 'output', 'parameter']
    for topC in topclasses:
        for key, param in aConfig[topC].items():
            #if not hasattr(aParserObj, key):
            argStr = '--'+key
            if isinstance(param, bool):
                aParserObj.add_argument(argStr, action='store_true', default=param)
            elif isinstance(param, int):
                aParserObj.add_argument(argStr, nargs='?', type=int, help='-', default=param, const=None)
            else:
                aParserObj.add_argument(argStr, nargs='?', type=str, help='-', default=param, const=None)

    # --- reparse
    aCmdLineArgs = aParserObj.parse_known_args(fRawArgs[1:])[0]

    # ---- insert/override commandline args
    configUpdate(aConfig, aCmdLineArgs)
    aConfig['cmdlineargs'] = aCmdLineArgs # keep for special case re-parse
    # commandline override of 'execLog' flag/boolean
    if aCmdLineArgs.showExecLog == True: aConfig['parameter']['execLog'] = True
    if aCmdLineArgs.hideExecLog == True: aConfig['parameter']['execLog'] = False

    # ---- resolve input patterns
    resolvePatterns(aCmdLineArgs.posargs, aConfig)
    if not verifyInput(aConfig, log=aLog):
        logMsg(aLog, "missing input.", 'error')
        return None,aLog

    # ---- resolve variable dict
    # aConfig['parameter']['variables'] is a dict with an arbitrary number of variables, i.e. strings parsed from
    # input filenames and/or offsets thereof. The item key is the variable name, to be cited in the config as $name
    # and the item value is again a dict with keys {
    #   'source': defines the input name to be used (e.g. 'img')
    #   'offset': defines an optional path offset (e.g. '../..'
    #   'RegEx': defines a RegEx, where group(1) of the match should be used as the variable
    #   'replace': defines a final search,replace pair to be applied  }
    if not 'variables' in aConfig['parameter']: aConfig['parameter']['variables']={}
    for aVarName,aVarDict in aConfig['parameter']['variables'].items():
        aVarDict['val'] = '-'
        try: aInputSrc = aVarDict['source']
        except: continue
        else:
            try: aSrcName = aConfig['input'][aInputSrc][0]
            except: continue
            else:
                aVarDict['val'] =  caseID(aSrcName, aVarDict)
                logMsg(aLog, "parsing variable %s=%s"%(aVarName,aVarDict['val']), 'info')
    # compile as new dict:
    aConfig['vardict'] = {xx: yy['val'] for xx, yy in aConfig['parameter']['variables'].items()}

    # --- custom environment variables
    # the env config dict allows to specify a set of environment variables to (re)set
    if 'env' in aConfig['parameter']:
        for envVar, val in aConfig['parameter']['env'].items():
            os.environ[envVar] = val
            logMsg(aLog, "setting environment variable %s=%s" % (envVar, val), 'info')

    # --- container check
    # we support a 'container' input for all modules with an external binary
    # for backward compatibility we add a flag to verify if the input key and the container exist:
    try: aConfig['parameter']['useContainer'] = os.path.isfile(aConfig['input']['container'][0])
    except: aConfig['parameter']['useContainer']  = False
    if aConfig['parameter']['useContainer']: logMsg(aLog, "container available at %s" %aConfig['input']['container'][0], 'info')
    try:
        if isinstance(aConfig['parameter']['options_container'], list):
            aConfig['parameter']['options_container'] = ','.join(aConfig['parameter']['options_container'])
    except: pass

    return aConfig,aLog

def containerCallStr(aConfig,fBindPaths,log=None):
    """build call str for container"""
    aContCall = 'apptainer exec'
    aPaths = fBindPaths[:]
    if 'options_container' in aConfig['parameter'] and aConfig['parameter']['options_container']:
        aContCall += ' %s' % aConfig['parameter']['options_container']
    # -- add explicit env variables
    for envVar, val in aConfig['parameter']['env'].items():
        aContCall += ' --env %s=%s' % (envVar, val)
        # note: do NOT add/configure environment paths that may override container internals, such as /usr/local
        # e.g. configuring as env a "FSLDIR=/usr/local/fsl" would override the container internal path
        if os.path.exists(val): aPaths.append(val)
    # -- compile bind paths
    aCompiledPaths = commonPaths(aPaths,maxOffset=2,reps=2)
    for xx in aCompiledPaths: aContCall += ' -B %s' % xx
    aContCall += ' %s' % aConfig['input']['container'][0]

    return aContCall
def commonPaths(fPathlist,maxOffset=1,reps=2,log=None):
    """replaces all paths in fPathslist with common path if not more than maxOffset levels away,
    e.g commonPaths(['/a/b/c', '/a/b/c/d', /a/b/e','/usr/local','a/f/g'] would yield ['/a/b','/usr/local','a/f/g'] """
    # the sorting ensures that candidates for a common path will be adjacent, i.e. we need not search all pairs
    aBuf = [os.path.realpath(xx) for xx in fPathlist ]
    aBuf = [os.path.dirname(xx) if os.path.isfile(xx) else xx for xx in aBuf ]
    for ii in range(reps):
        aBuf.sort()
        aRes = []
        aDepth0 = [xx.count(os.sep) for xx in aBuf]
        aProgress = False
        while len(aBuf)>1:
            aCommon = os.path.commonpath(aBuf[:2])
            aDepth1 = aCommon.count(os.sep)
            if aDepth1<2 or (aDepth1+maxOffset) < min(aDepth0[:2]):
                aRes.append(aBuf[0])
                aBuf.pop(0)
                aDepth0.pop(0)
            else:
                aRes.append(aCommon)
                aProgress = True
                aBuf=[ xx for xx in aBuf if not aCommon in xx]
                aDepth0 = [xx.count(os.sep) for xx in aBuf]

        if aBuf: aRes.append(aBuf[0])
        aBuf = list(set(aRes[:]))
        if not aProgress: break
    return aBuf



def moduleClose(fLog,fStartTime):
    # ---- close
    aProcessingTime = (time.time() - fStartTime) / 60.0
    logMsg(fLog, "done. processing time: %.2f minutes.\n" % aProcessingTime, 'info')
    fLog.closeLogger()


def NiftiDiff(fFileName1,fFileName2,log=None,voxtol=0.01):
    """evaluate voxelwise diff for Nifti volumes"""
    try:
        aImg1 = readNifti(fFileName1)
        aHdr1 = aImg1.header
    except:
        logMsg(log, "cannot read Nifti image %s"%fFileName1, 'error')
        return 1
    try:
        aImg2 = readNifti(fFileName2)
        aHdr2 = aImg2.header
    except:
        logMsg(log, "cannot read Nifti image %s" % fFileName2, 'error')
        return 1
    aData1 = aImg1.get_fdata().astype(np.int16)
    aData2 = aImg2.get_fdata().astype(np.int16)
    aVoxelSize1 = aHdr1.get_zooms()
    aVoxelSize2 = aHdr2.get_zooms()
    if not aVoxelSize1==aVoxelSize2:
        logMsg(log, "voxelsize mismatch: %s vs %s" %(str(aVoxelSize1),str(aVoxelSize1)), 'info')
        return 1
    aMask = aData1 > 0
    if np.count_nonzero(aMask)==0:
        return 0 if np.count_nonzero(aData2)==0 else 1

    aTotalDiff = np.sum((aData1-aData2)>voxtol)/np.size(aData1)

    return aTotalDiff

def getStandardArgParser(fModuleInfo,fRawArgs):
    """builds default argparser
    fArgs: dict with args as dicts :
             aArgs =  { '--refImg':  {'nargs': '?', 'help':'filename of reference image','default':None,'type':str, 'default':None,'const':None },
                '--invert': {  'help':  'invert transform', 'action':'store_true','default': False },
               '--interp': { 'help':  'interpolator', 'default': 'Linear','choices' : ('NearestNeighbor', 'Linear', 'BSpline', 'WindowedSinc', 'Hamming', 'Cosine', 'Welch', 'Lanczos', 'Blackman')}
              '--datatype' : { 'help': 'output datatype (input,short,float,uint,uchar) ', 'default': 'input','choices':('input', 'short', 'float', 'uint', 'uchar') },
               }
            ...
    fModuleInfo: tuple with module name,short description,docstr
    returns aParserObj,aCmdLineArgs
    """
    # ---- parse commandline args
    try: aDocStr=fModuleInfo[2] # default module __doc__
    except: aDocStr=fModuleInfo[1]
    aParserObj = argparse.ArgumentParser(description=aDocStr,  formatter_class=argparse.RawDescriptionHelpFormatter,conflict_handler='resolve')
    aParserObj.add_argument('-v', '--verbose', action='store_true', help='verbose flag', default=False)
    aParserObj.add_argument('-w', '--showExecLog', action='store_true', help='forward executable stdout/err', default=None)
    aParserObj.add_argument('-w', '--hideExecLog', action='store_true', help='hide executable stdout/err', default=None)
    aParserObj.add_argument('-l', '--log', nargs='?', type=str, help='logfile name', default=None, const=None)
    aParserObj.add_argument('-c', '--config', nargs='?', type=str, help='filename of json config file', default=None, const=None)
    aParserObj.add_argument('-d', '--outdir',  nargs='?', type=str, help='target directory for all output files',default=None,const=None)
    aParserObj.add_argument('--lid',nargs='?', type=str,  help='log ID prefix', default='')

    aParserObj.add_argument('posargs', nargs='*', help='input file(s)')

    aCmdLineArgs = aParserObj.parse_known_args(fRawArgs[1:])[0]
    aCmdLineArgs.sysargv = fRawArgs
    if len(aCmdLineArgs.sysargv)<2:
        aParserObj.print_help()
        aCmdLineArgs = None
    else:
        aCmdLineArgs.sysargv = [os.path.normpath(xx) for xx in aCmdLineArgs.sysargv if len(xx) > 0]
        aCmdLineArgs.posargs = [os.path.normpath(xx) for xx in aCmdLineArgs.posargs if len(xx) > 0]

    return aParserObj,aCmdLineArgs

def convertList(fList,type=float):
    """recursively convert list items to float or int if possible"""
    aRes = fList[:]
    for ii,xx in enumerate(fList):
        if isinstance(xx,list): xx=convertList(xx)
        else:
            try: xx=int(xx)
            except:
                try: xx=float(xx)
                except: pass
        aRes[ii]=xx
    return aRes

def convertDict(fDict,castfloat=False):
    """recursively walks dict and converts csv strings to lists (consumes dict)
    castfloat (False): if True then float numbers are converted to str (e.g. for json export)"""
    if isinstance(fDict,dict): aIter = fDict.items()
    elif isinstance(fDict,list): aIter = zip(range(len(fDict)),fDict)
    else: return fDict
    for key,val in aIter:
        if isinstance(val,dict): fDict[key]=convertDict(val,castfloat=castfloat)
        elif isinstance(val,list):
            fDict[key] = [convertDict(xx) for xx in val]
        elif isinstance(val, str):
            if ';' in val:
                val=[xx.split(',') if ',' in xx else xx for xx in val.split(';')]
            elif ',' in val: val = val.split(',')
            if isinstance(val,list): val = convertList(val)
            fDict[key] = val
        elif castfloat and isinstance(val, (float,np.float32)): fDict[key] = str(val)
    return fDict

def readConfig(fJSonFileName,log=None,verify=None):
    """reads json config file into dictionary and applies standard type conversions
    verify: give name of module, issues error if name does not match the _module field in the config"""
    if not fJSonFileName or not os.path.isfile(fJSonFileName):
        logMsg(log,"missing config file (pass as optional argument -c).",'error')
        return None
    logMsg(log,"reading config: %s" % fJSonFileName, 'info')
    try: aConfig = readJson(fJSonFileName)
    except Exception as aErr:
        logMsg(log, "cannot read config file %s: %s" % (fJSonFileName, aErr), 'error')
        return None
    if verify and not aConfig['_module'] == verify:
        logMsg(log,"config file mismatch: config %s is for module %s, not %s"%(fJSonFileName,aConfig['_module'],verify),'error')
        return None
    # --- make config dir available (support $confdir in match pattern)
    aConfig['confdir']=os.path.dirname(fJSonFileName)
    return convertDict(aConfig)

def configUpdate(fConfig, fCmdLineArgs,topclasses=['input','output','parameter']):
    """update config dict with fCmdLineArgs attributes. Only keys already present are updated. type is matched if
    possible. input class is special in that values are converted to lists """

    for key,val in vars(fCmdLineArgs).items():
        if val is None: continue
        for topC in topclasses:
            if key in fConfig[topC]:
                aType = type(fConfig[topC][key])
                if topC == 'input':
                    fConfig[topC][key] = val.split() if isinstance(val, str) else val
                else: fConfig[topC][key]= matchtype(val,fConfig[topC][key])
                break

def resolvePatterns(fPosArgs, fConfig,log=None):
    """resolves unix patterns for input items, returns list for each input object. searches directories passed
    as posargs for matches"""
    for key, val in fConfig['input'].items():
        if isinstance(val,list): aBuf = val
        else: aBuf=val.split(',')
        aRes=[]
        for ii,yy in enumerate(aBuf):
            if os.path.exists(yy):
                aRes.append(yy)
                continue
            yy = os.path.expandvars(yy)
            if os.path.exists(yy):
                aRes.append(yy)
                continue
            else:
                #  matches within posargs themselves
                aMatch0 = fnmatch.filter(fPosArgs,yy)
                if key.lower().endswith('dir'):
                    if fConfig['parameter']['searchDirContent']: aMatch0=[] # exclude dir as posargs if searchDirContent is set
                    else: aMatch0 = [xx for xx in aMatch0 if os.path.isdir(xx)]
                else: aMatch0 = [xx for xx in aMatch0 if os.path.isfile(xx)]
                aRes += aMatch0
                # search posarg dir for matches to pattern yy
                if fConfig['parameter']['searchDirContent']:
                    for xx in fPosArgs:
                        if yy and os.path.isdir(xx): # search posarg dir for matches to pattern yy
                            aMatch1 = glob.glob(os.path.join(xx,yy),recursive=True)
                            if key.lower().endswith('dir'): aMatch1 = [xx for xx in aMatch1 if os.path.isdir(xx)]
                            else: aMatch1 = [xx for xx in aMatch1 if os.path.isfile(xx)]
                            aRes += aMatch1
                    # -- support $confdir as path to config
                    if yy.startswith('$confdir'):
                        aMatch2 = glob.glob(yy.replace('$confdir',fConfig['confdir']), recursive=True)
                        aRes += aMatch2

        # --- consolidate:
        # an input may exist already that was assigned as optarg, which are given precedence, so matches
        # from posargs are ignored if input already contains valid paths
        if not isValidPath(fConfig['input'][key]): fConfig['input'][key] = aRes

def caseID(fInputFileName, fParamDict,log=None):
    """parses caseID from input file structure based on config. dict fParamDict:
    fParamDict['RegEx'] : regex to extract substring as group(1)
    fParamDict['offset'] : offset to fInputFileName
    fParamDict['replace']: [find,replace] pair of substring to replace
    """
    aBaseName = os.path.basename(os.path.realpath(os.path.join(fInputFileName, fParamDict['offset'])))
    if fParamDict['RegEx']:
        try:
            aMatch = re.match(fParamDict['RegEx'],aBaseName)
            aCaseID = aMatch.group(1)
        except:
            logMsg(log, 'failed to parse caseID via regEx:%s' %fParamDict['RegEx'], 'warning')
            aCaseID = aBaseName
    else: aCaseID = aBaseName
    aCaseID = aCaseID.replace( fParamDict['replace'][0], fParamDict['replace'][1] )
    logMsg(log, 'parsing caseID as:%s'%aCaseID, 'info')
    return aCaseID

def isValidPath(fList, all=False):
    """returns true if fList contains any valid paths, set all = True to demand ALL list items to be valid paths"""
    aMatch = [os.path.exists(xx) for xx in fList]
    if all: return all(aMatch)
    else: return any(aMatch)
def verifyInput(fConfig,log=None):
    """verifies that each input object (list) has at least 1 entry. Expects that input lists were compiled via
    resolvePatterns() and therefore list items themselves already exist"""
    aComplete=True
    aOptionals = fConfig['parameter']['optionalInput']
    if isinstance(aOptionals,str): aOptionals.split(',')
    logMsg(log, '--- INPUTS:', 'info')
    for key, val in fConfig['input'].items():
        if not val:
            aStatus = 'info' if key in aOptionals else 'error'
            if not key in aOptionals: aComplete = False
            logMsg(log, '   %s: -' % key, aStatus)
        else:
            if len(val) > 5:  aMsgStr = '   %s: %i files' % (key, len(val))
            else: aMsgStr = '   %s (%i): %s' % (key, len(val), str(val))
            logMsg(log, aMsgStr, 'info')

    return aComplete
def matchtype(val,refval):
    """convert type of val to be same as refval"""
    if isinstance(refval,str): val=str(val)
    elif isinstance(refval, bool):
        try: val = bool(val)
        except: pass
    elif isinstance(refval,int):
        try: val=int(float(val))
        except: pass
    elif isinstance(refval,float):
        try: val=float(val)
        except: pass
    elif isinstance(refval, list) and not isinstance(val, list): val=val.split(',')
    return val
def readJson(fJSonFileName):
    """reads json file into dictionary"""
    import json

    try:
        with open(fJSonFileName) as json_data:
            aJsonDict = json.load(json_data)
    except:
        raise Exception('Error in reading json MPL config file(%s).' %(fJSonFileName))
    else:
        # json module returns unicode objects, which can cause trouble when using later, so we convert all to UTF8 now:
        return convert2UTF8(aJsonDict)
def listFlatten(fList):
    aRes = []
    if not isinstance(fList, list): return [fList]
    for xx in fList:  aRes += listFlatten(xx)
    return aRes
def readITKToNumpy(fFileName):
    """read image via ITK, return data as numpy and header as dict"""
    import SimpleITK as sitk
    import Plib_image

    aImg = readITKimage(fFileName)
    return sitk.GetArrayFromImage(aImg), Plib_image.ITK_GetMetaDataAsDict(aImg)

def readITKimage(fFileName, **keywords):
    """read NIFTI or other compatible image file an return ITK image object (contains data and header)
    """

    import SimpleITK as sitk
    aImageFileName = os.path.realpath(fFileName)  # itk file reader will not accept symlinks
    aImg = sitk.ReadImage(aImageFileName)

    return aImg

def readNifti(fFileName, restoreScale=True):
    """read NIFTI file into nibabel object (contains data and header)
    Note nibabel works with proxies, i.e. image data may not actually be read until first use.
        
        e.g. img=Plib_FileIO.readNifti(fFileName)
             data=Plib_FileIO.GetNiftiDataAsNumpy(img)
             header=img.header
    scaling: nibabel applies the scaling (slope & offset) by default if defined in header.
             to get the unscaled data, use aRes.dataobj.get_unscaled()
             to get the scaling factors, use aRes.dataobj.slope and aRes.dataobj.inter
    """
    import nibabel as nib
    aRes=nib.load(fFileName)
    return aRes

def filterDuplicates(fList):
    """remove duplicates from list without destroying list order. Returns new list
    """
    seen = set()
    seen_add = seen.add
    return [ x for x in fList if x not in seen and not seen_add(x)]

def replaceFileExtension(fFileName, fNewExt):
    """replace file extension. Recognizes packages like .nii.gz as single extension"""
    [ aFilePath,aFileRoot,aFileExt]=splitFileNameSuffix(fFileName)
    return os.path.join(aFilePath,aFileRoot+fNewExt)

def replaceFilePath(fFileName, fNewPath):
    """replace file path in fFileName with fNewPath"""
    [aFilePath,aFileRoot]=os.path.split(fFileName)
    return os.path.join(fNewPath,aFileRoot)

def selectNewest(fFileList):
    """return file from fFilelist with most recent modification date"""
    if len(fFileList)==1: return fFileList[0]
    aModificationTime = [(os.path.getmtime(xx), xx) for xx in fFileList]
    aSortedTime = sorted(aModificationTime, key=lambda y: y[0])
    return aSortedTime[-1][1]
def splitFileNameSuffix(fFileName):
    """splits filename into path, root & extension. Differs from a normal os.path.split in that it supports multiple extensions, e.g. .nii.gz will be correctly split
        
        # supports multiple extensions of type .nii.gz etc.
        # additional extensions are stripped as long as they match the zip tuple below:
        # note that if fFilename is a directory it is returned under FileRoot and not path
        # this is so that dependent addFileNameSuffix which operate on FileRoot still work
        # if caller requires path to be returned as path, add a : if os.path.isdir(fFileName) check
        # on the return (e.g. ResDir)
        # avoid confusion by stripping trailing separators beforehand: .rstrip(os.sep)
        # NOTE: os.path.normpath is needed to ensure consistent behavior for paths w and w/o trailing slashes etc.
        # aZipExt=('.gz','.Z','.zip','.gzip','.bz')
        
    """

    MPLfmt_ZipPattern=".gz,.Z,.zip,.gzip,.bz"
    aZipExt=tuple(MPLfmt_ZipPattern.split(","))
    [aFilePath,aFileRoot]=os.path.split(os.path.normpath(fFileName))
    [aFileRoot,aFileExt]=os.path.splitext(aFileRoot)
    aFileExt2=aFileExt
    while aFileExt.startswith(aZipExt) and aFileExt2:
        [aFileRoot,aFileExt2]=os.path.splitext(aFileRoot)
        aFileExt=aFileExt2+aFileExt
    # catch special case of empty filename, which otherwise returns aFileRoot='.':
    if len(fFileName)<1: aFileRoot=''

    return [ aFilePath,aFileRoot,aFileExt]

def stripExtension(fFileName):
    """removes extension from filename, supports multiple extensions of type .nii.gz etc."""
    aPath, aName, aExtensions = splitFileNameSuffix(fFileName)
    return os.path.join(aPath,aName)

def stripParentPath(fPath,fLevel):
    """strips absolute parent path from fPath up to fLevel, i.e. for fLevel=0 this is equivalent to os.path.basename 
    e.g. stripParentPath('/this/that/theother/thefile.ext' ,1) = 'theother/thefile.ext'
    """
    return os.path.join(*os.path.normpath(fPath).split(os.path.sep)[-(1+fLevel):])

def skipExisting(fOutputFilename, aSkipMode,fLog,inputs=[]):
    """assess if execution should be skipped due to available output.
    aSkipMode = skip or update or overwrite
    overwrite: don't skip
    skip: skip if output exists
    update: only skip if existing output is newer than input
    """
    #if not aSkipMode: return False
    if aSkipMode=='overwrite': return False
    if os.path.exists(fOutputFilename):
        if aSkipMode=='update':
            aOutputModDate = os.path.getmtime(fOutputFilename)
            aNewer = [os.path.getmtime(xx)>aOutputModDate for xx in inputs]
            if any(aNewer):
                if fLog: fLog.logMsg("updating output %s (input changed). " % fOutputFilename,'info')
                return False
            else:
                if fLog: fLog.logMsg("output %s exists and is newer than input(s), skipping. " % fOutputFilename,'info')
                return True
        else:
            if fLog: fLog.logMsg("output %s exists already, skipping (skipAvailable is set). " % fOutputFilename, 'info')
            return True

def buildOutputName(fBaseName,outname=None,suffix=None, outdir=None, makedir=False, warn=False, log=None,ext=None,vardict={} ):

    if outname:
        if os.path.isabs(outname): aRes = outname
        else: aRes = os.path.join(os.path.dirname(fBaseName), os.path.basename(outname))
        if outname== 'overwrite input': aRes = fBaseName
    elif suffix: aRes = addFileNameSuffix(fBaseName,suffix,ext=ext)
    else:
        # if neither a name nor a suffix is supplied, then the output is not wanted, we return an empty str
        return ''
    # ---- redirect (optional)
    if outdir:
        if not os.path.isabs(outdir): outdir = os.path.normpath(os.path.join(os.path.dirname(fBaseName),outdir))
        if makedir and not os.path.isdir(outdir): os.makedirs(outdir)
        aRes = os.path.join(outdir, os.path.basename(aRes))

    # ---- variables
    for varName,varValue in vardict.items():
        aRes = aRes.replace(varName,varValue)

    # ---- warn if file exists
    if log is not None and warn and os.path.exists(aRes):
        log.logMsg('output file exists: %s'%aRes,'warning')

    return aRes

def writeJson(fJsonDict,fFilename):
    """writes json struct to file"""
    import json
    with open(fFilename,'w') as aFid:
        json.dump(fJsonDict,aFid,indent=4,sort_keys=False)

def writeCSV(fTable, fFileName,fDelimiter,log= None, **keywords):
    """write list/table as CSV file
    
        keywords:
            quoteLevel: csv.QUOTE_MINIMAL,  # csv writer quote level
            quoteChar: ',', # CSV delimiter
            delimiter: ',', # CSV delimiter
            lineterminator: "\n", # newline
            header: '' ,# text to prepend as header
            transpose: False # transpose table
    """
    
    import csv
    
    aParamSet={'quoteLevel': csv.QUOTE_MINIMAL,  # csv writer quote level
        'quoteChar': '"', # quoting character
        'delimiter': ',', # CSV delimiter
        'lineterminator': "\n", # newline
        'header': '' ,# text to prepend as header
        'transpose': False , # transpose table
        'surrogateescape': False , # filters surrogates, prevents exception on csv write
        'encoding': 'utf-8'
    }

    if keywords:
        for xx in keywords: aParamSet[xx]=keywords[xx]
    else: aParamSet['delimiter']=fDelimiter

    fQuoteChar='#'
    fQuoteLevel=csv.QUOTE_MINIMAL # csv.QUOTE_MINIMAL, QUOTE_NONE

    # ---- csv.writer will throw exception if table contains non-encodable surrogates
    if aParamSet['surrogateescape']:
        if log: log.logMsg(aParamSet['log'], "filtering for surrogates (utf-8)..." , 'info')
        for ii,row in enumerate(fTable):
            for kk,_ in enumerate(row):
                if isinstance(fTable[ii][kk], str):
                    fTable[ii][kk]=fTable[ii][kk].encode(aParamSet['encoding'], errors='ignore').decode(aParamSet['encoding']) # errors='surrogateescape'

    with open(fFileName, 'w',encoding=aParamSet['encoding']) as aFid:
        aCSV = csv.writer(aFid,delimiter=aParamSet['delimiter'],quotechar =aParamSet['quoteChar'],lineterminator=aParamSet['lineterminator'],quoting=aParamSet['quoteLevel'])
        if aParamSet['header']: aCSV.writerow([aParamSet['header']])
        if aParamSet['transpose']: aCSV.writerows(TableTranspose(fTable, RowAsList=True) )
        else: aCSV.writerows(fTable)


def writeITKimage(fITKImage, fFileName):
    """save ITK image to file
    """
    import SimpleITK as sitk
    aImageFileName = os.path.realpath(fFileName)  # itk file reader will not accept symlinks
    sitk.WriteImage(fITKImage, aImageFileName)

def writeITKTransform(fITKTransform, fFileName):
    """save ITK transform to file
    """
    import SimpleITK as sitk
    fITKTransform.WriteTransform(fFileName)


def writeNifti(fNiftiStruct, fFileName,log=None, **keywords):
    """write (Nibabel) NIFTI object to file
        
        keyword:
            log: logger object
            compression: file is zipped by default. Give compression level (default=8)
            resetslope: (True) sets slope&intercept to 1,0 if not explicitly specified. Note nibabel applies and
                        consumes the söpüe
    """
    
    import nibabel as nib
    
    fLog = None
    fCompressionLevel=8
    fResetSlope=True
    if keywords:
        if 'resetslope' in keywords: fResetSlope = keywords['resetslope']
        if 'compression' in keywords: fCompressionLevel = keywords['compression']


    try: nib.openers.Opener.default_compresslevel = fCompressionLevel
    except:
        if fLog:
            if log: log.logMsg(fLog, 'Could not set compression level. Check nibabel library version.', 'info')

    if fResetSlope and (fNiftiStruct.header.get_slope_inter()[0] is None):
        fNiftiStruct.header.set_slope_inter(1,0)
        aLogSupStr = '(rs)'
    else: aLogSupStr=''
    if fLog:
        if log: log.logMsg(fLog, 'saving Nifti %s as %s ' % (aLogSupStr,fFileName), 'info')

    #fNiftiStruct.to_filename(fFileName) # does not support Nifti1 (img/hdr) pair format
    nib.save(fNiftiStruct,fFileName)

def zipDir(fDirName,fDestArchiveName, removeSource=False,method='tarfile',log=None):
    """build tar.gz archive etc. from dir
    """
    import tarfile
    if method == 'tarfile':
        # derive method from archive extension:
        aPath, aBaseName, aExt = splitFileNameSuffix(fDestArchiveName)
        aModeLUT={'.tar': 'w', '.tar.gz': 'w:gz' ,'.tar.bz2': 'w:bz2' , '.tar.lzma': 'w:xz'   }
        try: aMode = aModeLUT[aExt]
        except:
            if log: log.logMsg('unsupported tar format %s. Supported are %s' % (aExt, str(aModeLUT.keys())), 'error')
            return
        log.logMsg('creating tarfile: %s' %fDestArchiveName, 'info')
        tar = tarfile.open(fDestArchiveName, aMode)
        tar.add(fDirName, arcname=os.path.basename(fDirName))
        tar.close()

    if method == 'gztar':
        aCmd = 'cd %s; tar -czf %s %s' % (os.path.dirname(fDirName), fDestArchiveName, os.path.basename(fDirName) )
        os.system(aCmd)

    if removeSource:
        log.logMsg('removing %s' %fDirName, 'info')
        shutil.rmtree(fDirName, ignore_errors=True)


def queryGPU(collect=['memory.total','memory.used','memory.free','temperature.gpu','gpu.pstate','utilization.gpu','utilization.memory'],log=None):

    """returns stats un current GPU usage/activity"""
    aCmd = "nvidia-smi --query-gpu=index,gpu_name,%s --format=noheader,nounits" %','.join(collect)
    p = subprocess.Popen(aCmd.split(' '), stdout=subprocess.PIPE)
    aStats, err = p.communicate()
    aBuf = str(aStats).replace('\\n',',').split(',')
    aRes={'index': aBuf[0], 'name': aBuf[1] }
    for ii,key in enumerate(collect):
        try: aRes[key]=float(str(aBuf[2+ii]))
        except: aRes[key]=aBuf[ii]
    logMsg(log, "GPU: %s" % str(aStats).replace('\\n', ','), 'info')
    return aRes
    return aRes

def isGPUavailable(limit=0,log=None,reps=6,interval=1.2):
    """returns True if the GPU usage is below limit, makes multiple (reps) samples"""
    aStats=[]
    for ii in range(reps):
        aStats.append(queryGPU(collect=['memory.total','memory.free','utilization.gpu','utilization.memory'],log=log))
        time.sleep(interval)
    print(aStats)
    aRes = all (xx['utilization.gpu'] < limit for xx in aStats)
    aMeanUsage = sum([xx['utilization.gpu']  for xx in aStats])/float(reps)
    logMsg(log,'GPU mean usage: %.1f %%; available:%s' % (aMeanUsage,str(aRes)), 'info')
    return aRes

def waitGPU(max=86400,interval=2,limit=0, log=None):
    """waits for GPU to become available. max = abort time in seconds, interval= check interval in seconds"""
    import time
    aStart = time.time()
    while not isGPUavailable(limit=limit,log=log) and (time.time() - aStart) < max:
        logMsg(log, 'GPU not available,waiting for %.1f more minutes'%((max+aStart-time.time())/60.), 'info')
        time.sleep(interval)
    aFinalState = isGPUavailable(limit=limit)
    return aFinalState

def tsp_query(fJobID):
    """query the status of job with ID fJobID"""
    aCmd0="tsp -i %i" %fJobID
    aTSQuery = subprocess.Popen(aCmd0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)
    aStatus1 = aTSQuery.communicate()[0]
    aRes = {}
    try: aStatus1=aStatus1.decode('utf-8')
    except: pass
    #aQres = ts_query(aJobID, aHostNameFull, aPKey, aOArg['MPLsetup'], aTS)
    #aDone = 'end' in list(aQres.keys())

    try:
        aBuf=[xx.split('time:') if 'time' in xx else xx.split(':') for xx in aStatus1.lower().split('\n')]
        for xx in aBuf:
            try: aRes[xx[0].strip().replace(' ','_')]=xx[1].strip()
            except: pass
    except: pass

    return aRes

def tsp_clearQueue():
    os.system('tsp -C')

def tsp_collectStdout(fJobID,fTargetfile,removeTmp=True):
    if tsp_getStatus(fJobID,match='queued'): return
    aOutfile = tsp_getOutFile(fJobID)
    if aOutfile:
        os.system('cat %s >> %s'%(aOutfile,fTargetfile))
        if removeTmp: os.remove(aOutfile)

def tsp_submit(fCmdStr,use=False, timeout=600, log=None,stdout='/dev/null'):
    aCLIstr = 'tsp ' if use else ''
    if use and timeout <= 0: aCLIstr += '-f '
    aCLIstr += fCmdStr

    logMsg(log, 'submitting: %s' %aCLIstr,'info')
    if use and timeout>0:
        aTSQuery = subprocess.Popen(aCLIstr, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)
        aJobID = aTSQuery.communicate()[0]
        try: aJobID=int(aJobID.decode('utf-8'))
        except Exception as aErr:
            logMsg(log, 'invalid jobID (%s) from tsp; job submission may have failed: %s'%(str(aJobID),str(aErr)), 'warning')
        else:
            aComplete,aExitStatus = tsp_waitUntilDone(aJobID, timeout=timeout, log=log)
            if not aComplete:
                logMsg(log, 'killing incomplete tsp job %i (status %s); job submission may have failed' %(aJobID,aExitStatus), 'warning')
                if tsp_getStatus(aJobID,match='running'):
                    os.system('tsp -k %i' %aJobID)
                    time.sleep(1)
            # collect stout
            # tsp will detach stdin/stdout/stderr, so we cannot keep redirection operators in the command
            # redirects should have been removed by the caller
            tsp_collectStdout(aJobID, stdout)
            # remove from queue
            os.system('tsp -r %i' %aJobID)

    else: os.system(aCLIstr)

def tsp_getStatus(fJobID,match=None):
    aCmd0 = "tsp -s %i" % fJobID
    aTSQuery = subprocess.Popen(aCmd0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)
    aStatus = aTSQuery.communicate()[0]
    try: aStatus=aStatus.decode('utf-8').replace('\n','')
    except: pass
    if match is None: return aStatus
    else: return match in aStatus

def tsp_getOutFile(fJobID):
    aCmd0 = "tsp -o %i" % fJobID
    aTSQuery = subprocess.Popen(aCmd0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)
    aFile = aTSQuery.communicate()[0]
    try: aFile=aFile.decode('utf-8').replace('\n','')
    except: pass
    if not os.path.isfile(aFile): return None
    else: return aFile

def tsp_isDone(fJobID):
    aStatus = tsp_getStatus(fJobID)
    return ("finished" in aStatus,aStatus)

def tsp_waitUntilDone(fJobID, timeout=60.,interval=None, log=None):
    """pauses & waits for tsp completion, aborts if timeout (in minutes) is reached
    interval: log report interval [minutes] (check interval is fixed at 10 seconds), if not specified will be set at 10% of timeout
    """
    aStartTime = time.time()
    aDone = False
    if not interval: interval = 0.05 * timeout
    aLastItSatus = ''
    while not aDone:
        aDone, aStatusStr =tsp_isDone(fJobID)
        aProcessingTime = (time.time() - aStartTime)/60.
        if aLastItSatus != aStatusStr:
            logMsg(log, 'tsp job %i status changed to %s after %.1f min.' % (fJobID, aStatusStr, aProcessingTime), 'info')

        if  aProcessingTime > timeout:
            logMsg(log, 'timeout after waiting a total of %.1f minutes for tsp job %i; giving up, last status:%s'
                   %(timeout,fJobID,aStatusStr), 'warning')
            break
        else:
            if aProcessingTime > interval and (aProcessingTime % interval) < 0.01667:
                logMsg(log, 'waiting for tsp job %i (%s for %.1f min). timeout in %.1f minutes' %(fJobID,aStatusStr,aProcessingTime,timeout-aProcessingTime), 'info')
            time.sleep(1)
        aLastItSatus = aStatusStr
    return aDone, aStatusStr
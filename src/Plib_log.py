#! /usr/bin/env python
"""standard routines for logging. All logging to memory, file and stdout should be handled through logger objects provided by the python logging library and setup using Plib_Log
    
    The main method to make a log entry is then via Plib_Log.logMsg call, which expects a logger object that contains
    one or more handlers. Verbose output to stdout is taken care of by adding a corresponding (stream) handler.
    Thus the same logMsg call will print to the logfile and (depending on chosen verbosity level) also to stdout.

"""

import logging
import inspect
import sys
def setupMainLogger(fModuleName,file=None,verbose=False):
    aRecordFormat = '%(asctime)s -- %(name)s -- %(levelname)s -- %(message)s'
    aLogLevelLUT = {'info': logging.INFO, 'warning': logging.WARNING, 'error': logging.ERROR,
                    'critical': logging.CRITICAL, 'debug': logging.DEBUG}
    aLoggerFormatter = logging.Formatter(aRecordFormat)
    aLog = logging.getLogger(fModuleName)  # if fLoggerID exists, this returns a handle to that logger
    if verbose:
        aLog.setLevel(logging.INFO)
    else:
        aLog.setLevel(logging.WARNING)
    aStreamHandler = logging.StreamHandler(stream=sys.stdout)
    aLog.addHandler(aStreamHandler)
    # ---- add handler for logfile (optional)
    if file:
        aFileHandler = logging.FileHandler(file)
        aLog.addHandler(aFileHandler)
    # ---- set formatting and log level for all handlers:
    for xx in aLog.handlers:
        xx.setFormatter(aLoggerFormatter)
        xx.setLevel(aLogLevelLUT['info'])
    return aLog

def logMsg(fLogger,fMsgString,fMode):
    """ send message string to logger, also prints to stdout if fVerbose flag is set, mode = 'info' or 'warning' or 'error' to raise an exception
     # update: include 'error' support within logger
     fLogger:  if fLogger is an instance (object) we will use directly to post the message there,
               if it is a path to an existing file we will append, if file does not exist, we'll try to create
               if a list we recursively apply to all content (will stop at first entry if fMode==ERROR)
     fMsgString: log message string to post
     fMode: string with log level to post message as. supported log levels: info,warning, error, critical, debug
    
     """
    import logging

    
    aLogLevelLUT={'info': logging.INFO,'warning':logging.WARNING,'error':logging.ERROR, 'critical':logging.CRITICAL, 'debug':logging.DEBUG}
    if fMode in aLogLevelLUT: aLogLevel=aLogLevelLUT[fMode]
    else: aLogLevel=logging.INFO
    
    # --- prepend name of caller to message string:
    aMsgString="(%s) " %(inspect.stack()[1][3])+fMsgString

    if isinstance(fLogger, (list,tuple) ): aLogList=fLogger
    else: aLogList=[fLogger]
    for xx in aLogList: 
         if isinstance(xx, logging.Logger): xx.log(aLogLevel, aMsgString)
    
    if aLogLevel>logging.ERROR:
        # close logger handler:
        # closeLogger(fLogger)
        raise Exception(fMsgString)
    
def recordProcessingTime(aLog,aXMLPar):
    """add log message with time elapsed since aXMLPar['Timer'] 
        aLog: logger object, 
        aXMLPar: dictionary with key 'Timer' where start time was recorded (in seconds
    """
    import time
    import logging
    
    # ------------------------------ add processing time to log
    if 'Timer' in aXMLPar:
        # ------------------------------  stop the timer and log time
        aXMLPar['Timer']=(time.time()-aXMLPar['Timer'])/60.0
        logMsg(aLog,"processing time: %.2f minutes.\n" % aXMLPar['Timer'],'info')

def closeLogger(aLog):
    """close logger instance"""
    
    import logging
    if not isinstance(aLog, logging.Logger): return
    logMsg(aLog,"closing logger handles for %s.\n" %(aLog)  ,'info')
    aHandlerList=aLog.handlers[:] # must make a copy since aLog is modified in the loop
    for xx in aHandlerList:
        xx.close()
        aLog.removeHandler(xx)

def Shutdown():
    """closes down logger & all associated handlers."""
    import logging
    logging.shutdown()
    #if isinstance(fLogger, logging.Logger):
def setStreamLogger(fLogger,fLevel,**keywords):
    """ sets level of stream logger (if present)"""
    import logging
    import logging.handlers
    
    if not isinstance(fLogger, logging.Logger): return
    for xx in fLogger.handlers:
        if 'stream' in str(xx).lower():
            xx.setLevel(fLevel)

def getFormatter(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'):
    import logging
    return logging.Formatter(format)


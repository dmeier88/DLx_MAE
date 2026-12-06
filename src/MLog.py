#! /usr/bin/env python
"""standard class for logging.

"""

import logging
import inspect
import sys

class ModuleLogger():
    """standard module logger
    """
    def __init__(self,fName, verbose=False, file=None):
        """
          fName: module name
          verbose: flag to set log level to info
          file: logfile name
        """

        self.name = fName

        self.recordFormat = '%(asctime)s -- %(name)s -- %(levelname)s -- %(message)s'
        self.logLevelLUT = {'info': logging.INFO, 'warning': logging.WARNING, 'error': logging.ERROR,
                        'critical': logging.CRITICAL, 'debug': logging.DEBUG}
        self.formatter = logging.Formatter(self.recordFormat)
        self.log = logging.getLogger(fName)  # if fLoggerID exists, this returns a handle to that logger
        if verbose or file:
            self.log.setLevel(logging.INFO)
        else:
            self.log.setLevel(logging.WARNING)
        if verbose:
            aStreamHandler = logging.StreamHandler(stream=sys.stdout)
            self.log.addHandler(aStreamHandler)
        # ---- add handler for logfile (optional)
        if file:
            aFileHandler = logging.FileHandler(file)
            self.log.addHandler(aFileHandler)
        # ---- set formatting and log level for all handlers:
        for xx in self.log.handlers:
            xx.setFormatter(self.formatter )
            xx.setLevel(self.getLogLevel('info'))

    def getLogLevel(self,logLevelStr):
        try: aLogLevel = self.logLevelLUT[logLevelStr]
        except: aLogLevel=logging.ERROR
        return aLogLevel

    def logMsg(self,fMsgString,fMode):
        """ send message string to logger, also prints to stdout if fVerbose flag is set, mode = 'info' or 'warning' or 'error' to raise an exception
         # update: include 'error' support within logger
         fLogger:  if fLogger is an instance (object) we will use directly to post the message there,
                   if it is a path to an existing file we will append, if file does not exist, we'll try to create
                   if a list we recursively apply to all content (will stop at first entry if fMode==ERROR)
         fMsgString: log message string to post
         fMode: string with log level to post message as. supported log levels: info,warning, error, critical, debug

         """

        aLogLevel=self.getLogLevel(fMode)

        # --- prepend name of caller to message string:
        aMsgString="(%s) " %(inspect.stack()[1][3])+fMsgString
        self.log.log(aLogLevel, aMsgString)

        if aLogLevel>logging.ERROR:
            # close logger handler:
            # closeLogger(fLogger)
            raise Exception(fMsgString)

    def recordProcessingTime(self,aXMLPar):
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
            self.logMsg("processing time: %.2f minutes.\n" % aXMLPar['Timer'],'info')

    def closeLogger(self):
        """close logger instance"""

        import logging
        if not isinstance(self.log, logging.Logger): return
        self.logMsg("closing logger handles for %s.\n" %(self)  ,'info')
        aHandlerList=self.log.handlers[:] # must make a copy since aLog is modified in the loop
        for xx in aHandlerList:
            xx.close()
            self.log.removeHandler(xx)

    def shutdown(self):
        """closes down logger & all associated handlers."""
        import logging
        logging.shutdown()
        #if isinstance(fLogger, logging.Logger):

    def setStreamLogger(self,fLevel,**keywords):
        """ sets level of stream logger (if present)"""
        import logging
        import logging.handlers

        if not isinstance(self.log, logging.Logger): return
        for xx in self.log.handlers:
            if 'stream' in str(xx).lower():
                xx.setLevel(fLevel)

    def getFormatter(self,format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'):
        return logging.Formatter(format)

    def getFilename(self):
        aRes=''
        if isinstance(self.log, logging.Logger):
            for xx in self.log.handlers:
                if 'file' in str(xx).lower(): aRes=xx.baseFilename
        return aRes

    def addFileLogger(self,fFilename):
        """adds file logger instance"""
        aFileHandler = logging.FileHandler(fFilename)
        self.log.addHandler(aFileHandler)

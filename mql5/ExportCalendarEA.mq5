//+------------------------------------------------------------------+
//|                                             ExportCalendarEA.mq5 |
//| Keeps a CSV file of the USD economic calendar fresh.             |
//|                                                                  |
//| READ-ONLY: this Expert Advisor only reads the built-in economic  |
//| calendar and writes one file. It contains NO trading functions:  |
//| it cannot place, check, modify or close an order or a position.  |
//|                                                                  |
//| What it does                                                     |
//|   A few seconds after it is attached, and then every 60 minutes, |
//|   it rewrites                                                    |
//|       <terminal data folder>\MQL5\Files\calendar_usd_live.csv    |
//|   with all USD events from 2018-01-01 to 14 days ahead.          |
//|                                                                  |
//| The file has the same columns as calendar_usd.csv from           |
//| ExportCalendar.mq5, so the same Python code reads both.          |
//| It is written to a temporary file first and then moved into      |
//| place, so a reader never sees a half-written file.               |
//+------------------------------------------------------------------+
#property description "Rewrites MQL5\\Files\\calendar_usd_live.csv every 60 minutes (USD calendar, 2018 to 14 days ahead). Read-only: no trading functions."
#property version     "1.00"

#define OUTPUT_FILE     "calendar_usd_live.csv"
#define TEMP_FILE       "calendar_usd_live.tmp"
#define FIRST_YEAR      2018
#define DAYS_AHEAD      14
#define TIMER_SECONDS   3600   // normal pause between two exports: 60 minutes
#define RETRY_SECONDS   60     // pause after a failed export
#define FIRST_SECONDS   5      // pause before the very first export

//--- turn the importance code into a short word
string ImportanceText(const ENUM_CALENDAR_EVENT_IMPORTANCE importance)
  {
   switch(importance)
     {
      case CALENDAR_IMPORTANCE_LOW:      return "LOW";
      case CALENDAR_IMPORTANCE_MODERATE: return "MODERATE";
      case CALENDAR_IMPORTANCE_HIGH:     return "HIGH";
     }
   return "NONE";
  }

//--- put text in quotes so that commas inside an event name do not break the CSV
string Quoted(string text)
  {
   StringReplace(text, "\"", "\"\"");
   return "\"" + text + "\"";
  }

//--- a number as text, or an empty field when the value is missing
string NumberOrEmpty(const bool has_value, const double value)
  {
   if(!has_value)
      return "";
   return DoubleToString(value, 6);
  }

//+------------------------------------------------------------------+
//| Write the calendar to the CSV file. Returns true on success.     |
//| On any failure the previous CSV file is left untouched.          |
//+------------------------------------------------------------------+
bool ExportCalendar()
  {
   datetime server_now = TimeTradeServer();
   datetime last_time  = server_now + DAYS_AHEAD * 24 * 60 * 60;   // 14 days ahead

   MqlDateTime last;
   TimeToStruct(last_time, last);

   int file = FileOpen(TEMP_FILE, FILE_WRITE | FILE_TXT | FILE_ANSI, 0, CP_UTF8);
   if(file == INVALID_HANDLE)
     {
      Print("ExportCalendarEA: cannot open ", TEMP_FILE, ", error ", GetLastError());
      return false;
     }
   FileWriteString(file, "time,event_id,event_name,importance,actual,forecast,previous,revised_previous\r\n");

   int total = 0;
   int future = 0;         // rows later than the current server time
   int failed_years = 0;

   //--- one request per year keeps each request small
   for(int year = FIRST_YEAR; year <= last.year; year++)
     {
      datetime from = StringToTime(StringFormat("%d.01.01 00:00", year));
      datetime to   = StringToTime(StringFormat("%d.01.01 00:00", year + 1)) - 1;
      if(to > last_time)
         to = last_time;

      MqlCalendarValue values[];
      ResetLastError();
      CalendarValueHistory(values, from, to, NULL, "USD");
      int count = ArraySize(values);
      int error = GetLastError();
      if(count == 0 && error != 0)
        {
         Print("ExportCalendarEA: year ", year, " failed, error ", error);
         failed_years++;
         continue;
        }

      for(int i = 0; i < count; i++)
        {
         //--- the event description holds the name and the importance
         MqlCalendarEvent event;
         string name = "";
         string importance = "NONE";
         if(CalendarEventById(values[i].event_id, event))
           {
            name = event.name;
            importance = ImportanceText(event.importance);
           }

         string line = TimeToString(values[i].time, TIME_DATE | TIME_SECONDS) + "," +
                       IntegerToString(values[i].event_id) + "," +
                       Quoted(name) + "," +
                       importance + "," +
                       NumberOrEmpty(values[i].HasActualValue(),   values[i].GetActualValue())   + "," +
                       NumberOrEmpty(values[i].HasForecastValue(), values[i].GetForecastValue()) + "," +
                       NumberOrEmpty(values[i].HasPreviousValue(), values[i].GetPreviousValue()) + "," +
                       NumberOrEmpty(values[i].HasRevisedValue(),  values[i].GetRevisedValue())  + "\r\n";
         FileWriteString(file, line);
         if(values[i].time > server_now)
            future++;
        }
      total += count;
     }
   FileClose(file);

   //--- never replace a good file with a bad one
   if(failed_years > 0 || total == 0)
     {
      PrintFormat("ExportCalendarEA: export NOT used (%d rows, %d failed year(s)). The old file is kept. Retry in %d seconds.",
                  total, failed_years, RETRY_SECONDS);
      FileDelete(TEMP_FILE);
      return false;
     }

   //--- move the finished file into place in one step
   ResetLastError();
   if(!FileMove(TEMP_FILE, 0, OUTPUT_FILE, FILE_REWRITE))
     {
      PrintFormat("ExportCalendarEA: cannot replace %s, error %d (is another program reading it?). Retry in %d seconds.",
                  OUTPUT_FILE, GetLastError(), RETRY_SECONDS);
      return false;
     }

   string message = StringFormat("ExportCalendarEA: %d rows (%d in the future) written to MQL5\\Files\\%s at server time %s",
                                 total, future, OUTPUT_FILE, TimeToString(server_now, TIME_DATE | TIME_SECONDS));
   Print(message);
   Comment(message + "\nNext export in 60 minutes. This EA is read-only: it has no trading functions.");
   return true;
  }

//+------------------------------------------------------------------+
//| Attached to a chart: start the timer.                            |
//+------------------------------------------------------------------+
int OnInit()
  {
   //--- the first export runs a few seconds after the start, from OnTimer
   EventSetTimer(FIRST_SECONDS);
   Print("ExportCalendarEA started: read-only calendar export, no trading functions.");
   return INIT_SUCCEEDED;
  }

//+------------------------------------------------------------------+
//| Removed from the chart: stop the timer.                          |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   EventKillTimer();
   Comment("");
  }

//+------------------------------------------------------------------+
//| Timer: export, then wait 60 minutes (or 60 seconds after a       |
//| failure, for example when the calendar has not loaded yet).      |
//+------------------------------------------------------------------+
void OnTimer()
  {
   EventKillTimer();
   bool ok = ExportCalendar();
   EventSetTimer(ok ? TIMER_SECONDS : RETRY_SECONDS);
  }

//+------------------------------------------------------------------+
//| Price ticks are ignored on purpose.                              |
//+------------------------------------------------------------------+
void OnTick()
  {
  }
//+------------------------------------------------------------------+
